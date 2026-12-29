---
icon: core/reading-a-result
description: What to look at first in a FitResult, which statistic answers which question, and how to save a result and read it again.
tags:
  - Python
  - Validation
---

# Reading and saving a result

`fit` returns a [`FitResult`][spectrafit_core.FitResult]. This page shows what to look at, in which order, and how
to keep the result in a file. The numbers belong to this fit of one line on a constant background:

```python
import numpy as np
from spectrafit_core import MeasurementData, compose, constant, fit, gaussian

x = np.linspace(0, 10, 200)
noise = np.random.default_rng(1).normal(0, 0.05, x.size)
y = 2.0 * np.exp(-0.5 * ((x - 4.0) / 0.6) ** 2) + 0.3 + noise

graph = compose(
    [gaussian("peak", amplitude=1.5, center=4.5, sigma=1.0), constant("bg", c=0.0)]
).build()
result = fit(graph, MeasurementData(x=x, y=y, sigma=np.full_like(x, 0.05)))
```

## Look at these first

```python
print(result.success, result.message)
for warning in result.warnings:
    print(warning.kind, warning.parameters)
for name, parameter in result.parameters.items():
    print(name, parameter.value, parameter.stderr, parameter.at_bound)
```

```text
True converged_ftol
bg.c 0.2963702023452092 0.004279285417418778 None
peak.amplitude 1.9999486070193715 0.013652046943727193 None
peak.center 4.001515070006323 0.004610995220613445 None
peak.sigma 0.5999085117128049 0.004955466900274998 None
```

1. **`success`** says that the solver stopped by itself at a point that passed the check for a minimum. It does not say that
   the model is right. `message` names the reason for the stop, and [Handling errors](handling-errors.md) what to do
   about a failure.
2. **`warnings`** name parameters that the data do not determine, or that ended on a bound. Read them after a success too.
3. **`stderr`** is one standard error. It is `None` when there is none to give, and `stderr_reason` often says why, for example
   `at_bound`. If two peaks overlap closely, it can be far too small, and a warning is not certain
   ([Limitations](../limitations.md#standard-errors)).
4. **The residuals** show what no number shows. Plot `result.residuals` against `x`: they should scatter around 0
   without a pattern.

## Which statistic answers which question

| Question | Field | How to read it |
|---|---|---|
| Does the model fit within the noise? | `reduced_chi2` | Near 1 if you gave the right `sigma`. Without `sigma` it is the variance of the noise, and 1 means nothing. |
| How large is the noise? | `residual_variance` | The square of the residual standard deviation, in units of `y` squared. `None` if you gave `sigma`. |
| Which of two models is better? | `aic`, `bic` | The lower one. Compare only fits of the same data with the same `noise_model`. |
| How much of the variation is explained? | `r_squared` | Always without weights. A negative value is worse than a flat line. |
| What is the plain sum of squares? | `rss` | Always without weights. |
| What did the solver minimise? | `chi2` | With `sigma` every residual is divided by it. Without, it equals `rss`. |

`noise_model` says which of these cases you have: `known_sigma` if every dataset has a `sigma`, and
`scale_from_residuals` if none has. The other cases, such as counts, are in
[What the numbers of a fit mean](../explanation/solver-selection.md).

```python
print(result.noise_model, result.reduced_chi2, result.r_squared)
```

```text
known_sigma 0.8715522150392516 0.9936405323676728
```

## The curves

All curves have one value for each data point, in the order of your data.

| Field | Content |
|---|---|
| `best_fit` | The whole model at the fitted values |
| `components` | One curve for each node, by its name: `result.components["peak"]` |
| `residuals` | Data minus `best_fit` |
| `init_fit` | The model at your start values |
| `dataset_slices` | The curves and statistics of each dataset of a joint fit |

For a finer grid use [`evaluate`][spectrafit_core.evaluate] with `result.parameters`.

## Save a result and read it again

```python
from pathlib import Path
from spectrafit_core import FitResult

Path("result.json").write_text(result.model_dump_json(), encoding="utf-8")
again = FitResult.model_validate_json(Path("result.json").read_text(encoding="utf-8"))
print(again.schema_version, again.parameters["peak.center"].value == result.parameters["peak.center"].value)
```

```text
0.2 True
```

- **Save the graph and the options too**, with the same two methods. A result holds the fitted values, not the model.
- **Use `model_dump_json()`, not `json.dumps`.** A bound can be infinite, and JSON has no number for that.
- **A statistic or a point of a curve that is not finite is `null` in the file** and NaN after reading. An infinite bound is `null` too, and infinite again after reading.
- **Some fields that are not used are left out of the file, others are `null`.** A program that reads it must accept both.

Files in the formats 0.1 and 0.2 stay readable. In a result of format 0.1 without a `noise_model`, `chi2` is the plain sum of squares
even if a `sigma` was given, and reading it warns about that.
[Wire compatibility](../reference/wire-compatibility.md) describes the format for programs in other languages.
