---
icon: lucide/file-json-2
description: The JSON between Python and the engine - what stays readable, the envelope of a stored payload, and the hashes of the schemas.
tags:
  - Rust
  - Python
---

# Wire compatibility

Python and the engine exchange JSON. This page says which JSON a version reads, how a stored request can name the
schema it was written by, and what a change of the format needs.

## The four payloads

| Rust type | Python model | Direction |
|---|---|---|
| `FitGraphSpec` | `FitGraph` | to the engine |
| `MeasurementInput` | `MeasurementData`, or a list of them | to the engine |
| `FitOptionsSpec` | `FitOptions` | to the engine |
| `FitResultSpec` | `FitResult` | from the engine |

## What stays readable

- **A payload written as `schema_version` `"0.1"` or `"0.2"` is read**, and so are data and options that
  name no version. Any other version is refused with `unsupported_schema_version`.
- **`"0.1"` is still what is written** for a graph, data and options that use none of the later fields. One that
  does is written as `"0.2"`. Results are always `"0.2"`.
- **An unknown field is refused, never skipped.** The one exception are results read by the Rust types, which skip it;
  `FitResult` in Python refuses it.
- **A new field is optional and has a default.** A payload without it keeps its meaning.

Reading a payload does not promise the same last digits. The solver may change between releases, and
[numerical determinism](https://github.com/Anselmoo/SpectraFit-Core/blob/main/ARCHITECTURE.md)
says what holds between machines.
A request stored with release 0.1.0 and a set of `"0.1"` graphs are fitted in the test suite and compared with their
recorded results: bit for bit in the fitted values on the type of processor that recorded them, within a small part of the
standard errors elsewhere.

## Writing JSON from Python

Write a graph, options or a result with `model_dump_json()` and read it with `model_validate_json()`:

```python
from spectrafit_core import FitGraph, gaussian

graph = FitGraph(nodes=[gaussian("peak", amplitude=1.0, center=0.0, sigma=1.0)])
text = graph.model_dump_json()
assert FitGraph.model_validate_json(text) == graph
```

A missing bound is infinite, and `model_dump_json()` writes it as `null`. `model_dump(mode="json")` returns a dictionary that still holds
the infinite numbers. `json.dumps` turns them into `-Infinity` and `Infinity`, which are not JSON, and other programs refuse the text. If you need a
dictionary, take `json.loads(graph.model_dump_json())`.

`schema_version` is set when the text is written. An object that uses a later field, such as options with a `budget`, can show
`"0.1"` in Python and `"0.2"` in its text. Options are `==` to those read back all the same, since the comparison takes the version of the text.

## The envelope

A graph, data and options may be given to the engine bare, or in an envelope:

```json
{
  "magic": "sfwire",
  "wire_major": 1,
  "schema_hash": "<64 hexadecimal digits>",
  "payload": {"schema_version": "0.1", "nodes": []}
}
```

`schema_hash` names the exact schema of the payload, which `schema_version` does not: a field can be added
without a new version. `WireEnvelope` writes and reads it in Python:

```python
from spectrafit_core import FitOptions, WireEnvelope

text = WireEnvelope.seal(FitOptions(solver="trf")).model_dump_json()
options = WireEnvelope[FitOptions].model_validate_json(text).payload
```

Every function of `spectrafit_core._core` that takes a graph, data or options as JSON takes either form. `fit` and the
other functions of `spectrafit_core` take models and send them bare. A JSON object with the key `magic` is an envelope,
everything else is bare.

An envelope that cannot be used raises `SpecError` before the graph is compiled. The checks run in this order:

| What is wrong | `kind` |
|---|---|
| `magic` is not `"sfwire"` | `invalid_envelope` |
| `wire_major` is another number than 1 | `unsupported_wire_major` |
| a field is missing, unknown or of the wrong type | `invalid_envelope` |
| the engine does not know the `schema_hash` | `unknown_schema_hash` |
| it knows the hash, but has no way from there to its own schema, for example since it belongs to another type | `unmigratable_schema` |

Then the payload is checked like a bare one. The line and column of a `ParseError` count from the start of the payload.

`WireEnvelope[...]` in Python accepts the hash of its own version only. Payloads of older schemas are for the engine,
which brings them to its own schema where it knows how. So far that is the result of 0.2.0-alpha.1, which is valid as it is.

## The schemas and their hashes

`crates/spectrafit-types/schema/` holds the JSON Schema of each payload and, in `hashes.json`, one SHA-256 for each.
`json.loads(_core.capabilities())` gives the same hashes as `schema_hashes`, and `wire_major`.

The schemas are generated from the code that reads the payloads. They say which fields there are, their types, which may be missing
and what they are then. They do not say which values make sense, such as a `min` below the `max`.

A number of a result that is not finite is written as `null`, since JSON has no NaN. The schema of the result allows it for
the statistics, the covariance, the curves (`best_fit`, `residuals`, `init_fit` and `components`, also for each dataset),
`gradient_norm_history` and the numbers of `iterations`. A successful fit has such values in its curves too, where the model is not defined at a masked
point. Rust and Python read them as NaN. The JSON Schema that Pydantic makes of `FitResult` does not show it for all of them,
so check a stored result against the file here.

The hash is taken over compact JSON with sorted keys, without titles, descriptions, comments and examples, and with
the lists `required` and `enum` in sorted order. So a comment or the order of the fields does not change it. A name, a
type, a default, an enum value (and with it a new model type) or a field that becomes required does.

Two tests hold everything together. One in Rust compares the files with the types, and
`tests/parity/test_wire_schema_parity.py` compares them with the Pydantic models. The two sides differ on purpose in a few places,
for example in fields the engine requires and Python always writes; the test lists each one.

## Changing the format

1. Change the Rust type and the Pydantic model. A new field gets a default, and is left out of the JSON when it is not used.
2. Write the schemas and hashes again:

    ```bash
    SPECTRAFIT_UPDATE_SCHEMA=1 cargo test -p spectrafit-types --features schema --test schema_hash
    ```

    The first run writes the files; run the command again without the variable to check them.

3. If a release has the old hash, add an entry to `MIGRATIONS` in `crates/spectrafit-types/src/wire.rs`. It is
   `Unchanged` when every old payload is valid as it is, `Rewrite` with a function on the raw JSON when it is not, and `Refused`
   with a reason when there is no way. Add a test with a stored payload.
4. Change `schema_version` when an old reader would misread the new payload, and `wire_major` only when the envelope itself changes.
