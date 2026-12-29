---
icon: core/handling-errors
description: What spectrafit-core raises and what to catch - ValidationError and its place, SpecError and its kind, EngineError and InternalError - and what is no exception.
tags:
  - Python
  - Validation
---

# Handling errors

A fit that does not reach a minimum is **not** an exception. It returns a result with `success=False`, and
[When a Fit Fails](../tutorials/gallery/failed_fit.md) says how to read it. One solver differs: `"varpro"`, also when `"auto"` picks it. In a fit
without bounds it can raise a `SpecError` that begins with `VarPro solve failed`, for example with `LostPatience` when it runs out of evaluations. An exception means that there is no result.

## What to catch

| Exception | Raised when | Is a `ValueError` | Is a `SpectraFitError` |
|---|---|---|---|
| `pydantic.ValidationError` | an object is built from wrong values: `MeasurementData`, `FitGraph`, `FitOptions`, `Parameter` | yes | no |
| `SpecError` | the request cannot be fitted, or an option is wrong | yes | yes |
| `ParseError`, `OutOfTableError`, `PayloadTooLargeError` | special cases of `SpecError` | yes | yes |
| `EngineError` | the request is valid, but the engine could not produce a result | no | yes |
| `InternalError` | the engine has a bug; please report it with the message | no | yes |

So `except ValueError` catches wrong input, and `except SpectraFitError` alone does **not**: it misses the
`ValidationError` of Pydantic. A program that fits what others send catches both kinds:

```python
import numpy as np
from pydantic import ValidationError
from spectrafit_core import FitGraph, FitOptions, MeasurementData, SpectraFitError, fit, gaussian


def fit_peak(x, y, solver="lm"):
    try:
        data = MeasurementData(x=x, y=y)
        graph = FitGraph(nodes=[gaussian("peak", amplitude=1.0, center=0.0, sigma=1.0)])
        result = fit(graph, data, FitOptions(solver=solver))
    except ValidationError as error:
        first = error.errors()[0]
        return f"wrong input at {first['loc']}: {first['msg']}"
    except SpectraFitError as error:
        return f"{type(error).__name__} {error.kind}, node {error.node}, parameter {error.param}"
    return result if result.success else f"no minimum: {result.message}"


x = np.linspace(-5.0, 5.0, 101)
y = np.exp(-0.5 * x**2)
print(fit_peak([0.0, 1.0], [1.0, float("nan")]))
print(fit_peak(x, y, solver="unknown"))
```

```text
wrong input at ('y',): Value error, values must be finite (no NaN/inf), but the one at index 1 is nan
SpecError unrecognised_solver, node None, parameter None
```

An argument of the wrong Python type, or a parameter name that a shape factory does not know, can raise a plain `TypeError`, as in any
Python function. That is a mistake in the calling program, so the example lets it through.

## Where the error is

- **`ValidationError`** lists every problem in `error.errors()`. Each entry has the place in `loc`, the text in `msg` and the
  value in `input`. The place is a path: `("nodes", 0, "parameters", "sigma")` is the parameter `sigma` of the first node. It is
  empty when the problem concerns the object as a whole, such as `x` and `y` of different lengths; the text then says what is wrong.
- **`SpecError`** and the other classes of this package have `kind`, a fixed word to test for, and `node` and `param` where the
  problem belongs to one. Test `kind` and not the message, whose wording can change. All kinds are listed in the
  [reference](../reference/python/core-api.md#errors).
- **`ParseError`** adds `line` and `column`, `OutOfTableError` adds `index` and `dataset`, and `PayloadTooLargeError` adds `bytes` and `limit`.

## `EngineError` and `InternalError`

Neither is a `ValueError`, because the input is not at fault. After an `EngineError` another solver or other settings can help. An
`InternalError` is a `RuntimeError`: a panic inside the engine that was caught, so the process goes on. Do not retry it; report the
message.

## Many fits in one call

[`fit_batch`](../reference/batch-fit.md) and [`fit_multistart`](../reference/multistart.md) do not raise for a single
fit that fails. They return a `BatchItemError` or a `MultistartRowError` with `index` and `message` in its place. A `BatchItemError` also
has the `kind`, `node` and `param` of the error that the single fit raises. An error in what all fits share is raised for the whole call.

## Before a fit

[`describe`](choosing-a-solver.md#asking-before-the-data-exist) lists what is wrong with a graph and its options without
raising, and without data. An empty list of problems does not promise that the fit runs.
