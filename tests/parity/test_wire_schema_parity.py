"""The Pydantic models and the Rust types describe the same JSON.

``crates/spectrafit-types/schema/*.json`` holds the schemas of the Rust types; a Rust test
(``tests/schema_hash.rs`` of that crate) holds the files to the types. Here each one is compared with
the ``model_json_schema()`` of its Pydantic mirror. The two generators word the same thing differently, and the
sides differ on purpose in a few places, so both schemas are normalised first:

1. **Notation.** Titles, descriptions and examples go; a ``$ref`` names the Rust struct on both sides;
   an enum stands at its place; ``const`` is an enum of one; the order of fields, of enum values and of
   ``anyOf`` does not count.
2. **Limits on values** (``minimum`` and the like) go. Pydantic states them in the schema, the engine
   checks them after decoding, with typed errors.
3. **Defaults.** An infinite bound is ``null``, as it is written. A field that may be missing
   and names no default, since Pydantic fills it from a factory, has the empty value of its type.
4. **Fields that Python always writes.** The engine requires them, the model has a default. ``ALWAYS_WRITTEN``
   lists them; on the Python side they count as required.
5. **Named differences.** ``DIFFERENCES`` gives, for each, what both sides say, and ``OPEN_IN_RUST`` the
   structs that take further fields in Rust only. An entry that is not true any more fails too.

Names, types, ``null``, defaults, required fields, enum values and whether a struct refuses further
fields are compared; whatever is not listed has to be equal.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from pydantic import TypeAdapter
from spectrafit_core import BandedNoise, FitGraph, FitOptions, FitResult, MeasurementData, _core
from spectrafit_core.models import ModelNodeSpec, Parameter
from spectrafit_core.relations import Relation

SCHEMAS = Path(__file__).resolve().parents[2] / "crates" / "spectrafit-types" / "schema"

MIRRORS: dict[str, TypeAdapter[Any]] = {
    "FitGraphSpec": TypeAdapter(FitGraph),
    "MeasurementInput": TypeAdapter(MeasurementData | list[MeasurementData]),
    "FitOptionsSpec": TypeAdapter(FitOptions),
    "FitResultSpec": TypeAdapter(FitResult),
}

#: Names of the structs inside, Pydantic to Rust.
STRUCTS = {
    "Parameter": "ParameterSpec",
    "ModelNodeSpec": "ModelNodeSpec",
    "ReferenceTable": "TableSpec",
    "ExprEdge": "ExprEdge",
    "Operator": "OperatorSpec",
    "Relation": "RelationSpec",
    "RelationResult": "RelationResultSpec",
    "MeasurementData": "MeasurementSpec",
    "BandedNoise": "BandedNoiseSpec",
    "Budget": "BudgetSpec",
    "ParameterResult": "ParameterResultSpec",
    "DatasetSlice": "DatasetSliceSpec",
    "OperatorRun": "OperatorRunSpec",
    "OdeSolve": "OdeSolveSpec",
    "Regularisation": "RegularisationSpec",
    "DerivedQuantity": "DerivedQuantitySpec",
    "Stationarity": "StationaritySpec",
    "RngRecord": "RngRecordSpec",
    "SearchMinimum": "SearchMinimumSpec",
    "IterationRecord": "IterationRecord",
    "ResultWarning": "ResultWarningSpec",
}

#: Rule 4, by Rust struct. For a result it is the engine that always writes the field.
ALWAYS_WRITTEN: dict[str, set[str]] = {
    "FitGraphSpec": {"schema_version"},
    "ParameterSpec": {"min", "max", "vary"},
    "RelationSpec": {"min", "max"},
    "BandedNoiseSpec": {"kind"},
    "FitOptionsSpec": {"solver", "max_iterations", "tolerance"},
    "ParameterResultSpec": {"name", "vary"},
    "FitResultSpec": {
        "schema_version",
        "parameters",
        "chi2",
        "reduced_chi2",
        "r_squared",
        "dof",
        "aic",
        "bic",
        "n_iter",
        "success",
        "message",
        "best_fit",
        "residuals",
        "init_fit",
        "components",
    },
}

#: The structs of a result. The engine reads one with fields it does not know, such as one of a later
#: version, while the Pydantic models refuse it.
OPEN_IN_RUST = {
    "FitResultSpec",
    "ParameterResultSpec",
    "DatasetSliceSpec",
    "OperatorRunSpec",
    "OdeSolveSpec",
    "RelationResultSpec",
    "RegularisationSpec",
    "DerivedQuantitySpec",
    "StationaritySpec",
    "RngRecordSpec",
    "SearchMinimumSpec",
    "IterationRecord",
    "ResultWarningSpec",
}

NUMBER_OR_NULL = ["any of", "null", "number"]
TEXT_OR_NULL = ["any of", "null", "string"]
POINTS = ["array", ["array", "number"]]
RULES = ["enum", "error", "mask"]
VALUES = ["array", "number"]
VALUES_OR_NULL = ["array", NUMBER_OR_NULL]

#: ``(Rust struct, field, "type" or "default")`` to what Rust and what Python says.
DIFFERENCES: dict[tuple[str, str, str], tuple[Any, Any]] = {
    # Without a version, data and options are read as every supported one; Python writes its own.
    ("MeasurementSpec", "schema_version", "type"): (TEXT_OR_NULL, "string"),
    ("MeasurementSpec", "schema_version", "default"): (None, "0.1"),
    ("FitOptionsSpec", "schema_version", "type"): (TEXT_OR_NULL, "string"),
    ("FitOptionsSpec", "schema_version", "default"): (None, "0.1"),
    # No rule for values that are not finite is the rule "error".
    ("MeasurementSpec", "nonfinite", "type"): (["any of", "null", RULES], RULES),
    ("MeasurementSpec", "nonfinite", "default"): (None, "error"),
    # A flat list is accepted in Python and written as points with one coordinate.
    ("MeasurementSpec", "x", "type"): (POINTS, ["any of", ["array", "number"], POINTS]),
    # The engine writes one of four names and reads any.
    ("OperatorRunSpec", "path", "type"): (
        "string",
        ["enum", "cumulative", "direct", "fft", "pointwise"],
    ),
    # A result of an old version may lack them; the engine always writes them.
    ("ParameterResultSpec", "name", "type"): ("string", TEXT_OR_NULL),
    ("FitResultSpec", "covariance_param_order", "type"): (
        ["array", "string"],
        ["any of", "null", ["array", "string"]],
    ),
    ("FitResultSpec", "covariance_param_order", "default"): ([], None),
    # ``null`` stands for a statistic that is not finite. The models read it as NaN in a validator, which
    # their schema does not show.
    ("DatasetSliceSpec", "chi2", "type"): (NUMBER_OR_NULL, "number"),
    ("FitResultSpec", "chi2", "type"): (NUMBER_OR_NULL, "number"),
    ("FitResultSpec", "reduced_chi2", "type"): (NUMBER_OR_NULL, "number"),
    ("FitResultSpec", "r_squared", "type"): (NUMBER_OR_NULL, "number"),
    ("FitResultSpec", "aic", "type"): (NUMBER_OR_NULL, "number"),
    ("FitResultSpec", "bic", "type"): (NUMBER_OR_NULL, "number"),
    ("FitResultSpec", "rss", "type"): (NUMBER_OR_NULL, "number"),
    ("SearchMinimumSpec", "chi2", "type"): (NUMBER_OR_NULL, "number"),
    ("IterationRecord", "cost", "type"): (NUMBER_OR_NULL, "number"),
    ("IterationRecord", "gradient_norm", "type"): (NUMBER_OR_NULL, "number"),
    ("IterationRecord", "step_norm", "type"): (NUMBER_OR_NULL, "number"),
    ("IterationRecord", "lambda", "type"): (NUMBER_OR_NULL, "number"),
    ("IterationRecord", "rho", "type"): (NUMBER_OR_NULL, "number"),
    # The same for a value that is not finite in an array: a point where the model is not defined, or a
    # gradient beyond the range of a float.
    ("DatasetSliceSpec", "best_fit", "type"): (VALUES_OR_NULL, VALUES),
    ("DatasetSliceSpec", "residuals", "type"): (VALUES_OR_NULL, VALUES),
    ("FitResultSpec", "best_fit", "type"): (VALUES_OR_NULL, VALUES),
    ("FitResultSpec", "residuals", "type"): (VALUES_OR_NULL, VALUES),
    ("FitResultSpec", "init_fit", "type"): (VALUES_OR_NULL, VALUES),
    ("FitResultSpec", "components", "type"): (["map", VALUES_OR_NULL], ["map", VALUES]),
    ("FitResultSpec", "gradient_norm_history", "type"): (VALUES_OR_NULL, VALUES),
    # Python fills it from the other statistics.
    ("FitResultSpec", "rss", "default"): (None, "no empty value"),
}


def _type(schema: dict[str, Any], defs: dict[str, Any], names: dict[str, str]) -> Any:
    """What a schema allows, in one notation for both sides."""
    match schema:
        case {"$ref": ref}:
            name = ref.removeprefix("#/$defs/")
            if "properties" not in defs[name]:
                return _type(defs[name], defs, names)
            return ["struct", names.get(name, name)]
        case {"anyOf": choices}:
            allowed = [_type(c, defs, names) for c in choices]
            return ["any of", *sorted(allowed, key=json.dumps)]
        case {"const": value}:
            return ["enum", value]
        case {"enum": values}:
            return ["enum", *sorted(values)]
        case {"type": "array", "items": items}:
            return ["array", _type(items, defs, names)]
        case {"type": "object", "additionalProperties": dict(values)}:
            return ["map", _type(values, defs, names)]
        case {"type": str(plain)} if plain in {"string", "number", "integer", "boolean", "null"}:
            return plain
    msg = f"no rule for {schema}"
    raise AssertionError(msg)


def _default(field: dict[str, Any], kind: Any) -> Any:
    if "default" in field:
        value = field["default"]
        return None if isinstance(value, float) and math.isinf(value) else value
    match kind:
        case ["array", *_]:
            return []
        case ["map", *_]:
            return {}
    return "no empty value"


def _body(name: str, body: dict[str, Any], schema: dict[str, Any], *, python: bool) -> Any:
    """One struct, field by field, after rules 1 to 5."""
    defs, names = schema.get("$defs", {}), STRUCTS if python else {}
    required = set(body.get("required", ()))
    if python:
        again = required & ALWAYS_WRITTEN.get(name, set())
        assert not again, f"{name}: {again} have no default, so ALWAYS_WRITTEN need not list them"
        required |= ALWAYS_WRITTEN.get(name, set())
    fields: dict[str, Any] = {}
    for field, spec in body["properties"].items():
        facts = {"type": _type(spec, defs, names), "required": field in required}
        if field not in required:
            facts["default"] = _default(spec, facts["type"])
        for what in ("type", "default"):
            if python and (name, field, what) in DIFFERENCES:
                rust, own = DIFFERENCES[name, field, what]
                assert facts[what] == own, f"{name}.{field}: the {what} in DIFFERENCES is outdated"
                facts[what] = rust
        fields[field] = facts
    closed = body.get("additionalProperties") is False
    if python and name in OPEN_IN_RUST:
        assert closed, f"{name} takes further fields in Python too"
        closed = False
    return {"closed": closed, "fields": fields}


def normalised(name: str, schema: dict[str, Any], *, python: bool) -> dict[str, Any]:
    """The payload ``name`` and every struct in it, in the notation of the module's text."""
    names = STRUCTS if python else {}
    defs = schema.get("$defs", {})
    out = {
        names.get(k, k): _body(names.get(k, k), d, schema, python=python)
        for k, d in defs.items()
        if "properties" in d
    }
    if "properties" in schema:
        out[name] = _body(name, schema, schema, python=python)
    else:
        out[name] = _type(schema, defs, names)
    return out


def _rust_schema(name: str) -> dict[str, Any]:
    return json.loads((SCHEMAS / f"{name}.json").read_text(encoding="utf-8"))


def _rust(name: str) -> dict[str, Any]:
    return normalised(name, _rust_schema(name), python=False)


def _python(name: str) -> dict[str, Any]:
    return normalised(name, MIRRORS[name].json_schema(), python=True)


@pytest.mark.parametrize("name", MIRRORS)
def test_the_models_and_the_rust_types_have_one_schema(name: str) -> None:
    rust, python = _rust(name), _python(name)
    assert rust.keys() == python.keys()
    for struct, body in rust.items():
        assert python[struct] == body, struct


def test_every_listed_exception_is_used() -> None:
    """Each entry names a field that exists and that Rust describes as the entry says."""
    rust = {struct: body for name in MIRRORS for struct, body in _rust(name).items()}
    for (struct, field, what), (engine, own) in DIFFERENCES.items():
        assert rust[struct]["fields"][field][what] == engine, (struct, field)
        assert engine != own, (struct, field)
    for struct, fields in ALWAYS_WRITTEN.items():
        required = {k for k, v in rust[struct]["fields"].items() if v["required"]}
        assert fields <= required, struct
    assert {s for s, b in rust.items() if isinstance(b, dict) and not b["closed"]} == OPEN_IN_RUST


def _keys(value: Any) -> set[str]:
    return set(json.loads(value))


def test_what_counts_as_always_written_is_written() -> None:
    """The smallest models and a result of the engine hold every field of ``ALWAYS_WRITTEN``."""
    node = ModelNodeSpec(id="c", model_type="constant", parameters={"c": Parameter(value=1.0)})
    graph, options = FitGraph(nodes=[node]), FitOptions()
    data = MeasurementData(x=[0.0, 1.0, 2.0], y=[1.0, 1.1, 0.9])
    written = {
        "FitGraphSpec": _keys(graph.model_dump_json()),
        "ParameterSpec": _keys(node.parameters["c"].model_dump_json()),
        "RelationSpec": _keys(Relation.ordered("a.c", "b.c").model_dump_json()),
        "BandedNoiseSpec": _keys(BandedNoise(bandwidth=0, diagonals=[[1.0]]).model_dump_json()),
        "FitOptionsSpec": _keys(options.model_dump_json()),
    }
    request = (m.model_dump_json() for m in (graph, data, options))
    raw = json.loads(_core.fit(*request))
    written["FitResultSpec"] = set(raw)
    written["ParameterResultSpec"] = set(raw["parameters"]["c.c"])
    assert written.keys() == ALWAYS_WRITTEN.keys()
    for struct, fields in ALWAYS_WRITTEN.items():
        assert fields <= written[struct], struct


def test_a_statistic_that_is_not_finite_is_read_as_nan() -> None:
    """The difference that ``DIFFERENCES`` states for ``null`` is one of the schema only."""
    fields = [
        f
        for (s, f, what), (r, _) in DIFFERENCES.items()
        if s == "FitResultSpec"
        if r == NUMBER_OR_NULL
    ]
    assert len(fields) == 6
    result = FitResult.model_validate({"schema_version": "0.2", **dict.fromkeys(fields)})
    assert all(math.isnan(getattr(result, field)) for field in fields)


def _line(x: list[float], y: list[float], slope: float) -> tuple[FitGraph, MeasurementData]:
    start = {"slope": Parameter(value=slope), "intercept": Parameter(value=1.0)}
    node = ModelNodeSpec(id="m", model_type="linear", parameters=start)
    return FitGraph(nodes=[node]), MeasurementData(x=x, y=y)


def _logarithm(*, masked: bool) -> tuple[FitGraph, MeasurementData]:
    """The model is not defined at the first point, x = -1."""
    start = {"amplitude": Parameter(value=1.0), "x_off": Parameter(value=0.7)}
    node = ModelNodeSpec(id="m", model_type="logarithmic", parameters=start)
    x = [-1.0, -0.5, 0.2, 0.8, 1.5, 2.3, 3.1, 4.0, 5.0, 6.0]
    y = [0.0, *(2.0 * math.log(v + 0.8) for v in x[1:])]
    mask = [masked] + [False] * (len(x) - 1)
    return FitGraph(nodes=[node]), MeasurementData(x=x, y=y, mask=mask)


#: A request, how often it gives its data, whether the fit succeeds, and the arrays that hold a ``null``.
POINT_ARRAYS = {"best_fit", "residuals", "init_fit"}
WITH_NULL = {
    "masked point": (_logarithm(masked=True), 1, True, POINT_ARRAYS),
    "masked point, two datasets": (_logarithm(masked=True), 2, True, POINT_ARRAYS),
    "failed fit": (_logarithm(masked=False), 1, False, POINT_ARRAYS),
    "gradient too large": (
        _line([0.0, 1e158, 2e158, 3e158], [1e150, 2e150, 2e150, 5e150], 1e-20),
        1,
        False,
        {"gradient_norm_history"},
    ),
}


@pytest.mark.parametrize("case", WITH_NULL)
def test_a_result_with_null_in_an_array_is_valid_and_is_read(case: str) -> None:
    """What the engine writes is valid by the committed schema, and ``FitResult`` reads it as NaN."""
    (graph, data), copies, success, arrays = WITH_NULL[case]
    several = "[" + ",".join([data.model_dump_json()] * copies) + "]"
    text = _core.fit(graph.model_dump_json(), several, FitOptions(solver="lm").model_dump_json())
    raw = json.loads(text)
    assert raw["success"] is success
    assert {k for k, v in raw.items() if isinstance(v, list) and None in v} == arrays
    if "best_fit" in arrays:
        assert None in raw["components"]["m"]
    for part in raw["dataset_slices"] if copies > 1 else ():
        assert None in part["best_fit"]
        assert None in part["residuals"]

    errors = jsonschema.Draft202012Validator(_rust_schema("FitResultSpec")).iter_errors(raw)
    assert [e.json_path for e in errors] == []
    result = FitResult.model_validate_json(text)
    for name in arrays:
        read = [math.isnan(v) for v in getattr(result, name)]
        assert read == [v is None for v in raw[name]], name


def _renamed(schema: dict[str, Any]) -> None:
    schema["properties"]["max_iter"] = schema["properties"].pop("max_iterations")


def _other_type(schema: dict[str, Any]) -> None:
    schema["properties"]["solver"]["type"] = "integer"


def _other_default(schema: dict[str, Any]) -> None:
    schema["properties"]["jacobian"]["default"] = "finite_difference"


def _fewer_values(schema: dict[str, Any]) -> None:
    schema["properties"]["noise_scale"]["enum"].pop()


def _now_required(schema: dict[str, Any]) -> None:
    schema["required"] = ["ridge"]


def _open(schema: dict[str, Any]) -> None:
    del schema["additionalProperties"]


@pytest.mark.parametrize(
    "change",
    [_renamed, _other_type, _other_default, _fewer_values, _now_required, _open],
)
def test_a_change_on_one_side_is_seen(change: Any) -> None:
    schema = copy.deepcopy(MIRRORS["FitOptionsSpec"].json_schema())
    want = _rust("FitOptionsSpec")
    assert normalised("FitOptionsSpec", schema, python=True) == want
    change(schema)
    assert normalised("FitOptionsSpec", schema, python=True) != want


#: Keys of a schema that say nothing about what is valid, as in ``json_schema.rs``.
ANNOTATIONS = {"$comment", "$schema", "description", "examples", "title"}


def _hashed(schema: Any) -> Any:
    match schema:
        case dict():
            out = {}
            for key, value in schema.items():
                match key:
                    case "properties" | "$defs":
                        out[key] = {name: _hashed(inner) for name, inner in value.items()}
                    case "required" | "enum":
                        out[key] = sorted(value)
                    case "default":
                        out[key] = value
                    case _ if key not in ANNOTATIONS:
                        out[key] = _hashed(value)
            return out
        case list():
            return [_hashed(item) for item in schema]
    return schema


def test_the_hashes_are_the_sha256_of_the_committed_schemas() -> None:
    """``hashlib`` over the text that ``json_schema.rs`` describes gives the committed hashes."""
    hashes = json.loads((SCHEMAS / "hashes.json").read_text(encoding="utf-8"))
    assert hashes.keys() == MIRRORS.keys()
    for name, digest in hashes.items():
        text = json.dumps(_hashed(_rust_schema(name)), sort_keys=True, separators=(",", ":"))
        assert hashlib.sha256(text.encode()).hexdigest() == digest, name
