---
icon: lucide/git-branch
description: Fit one spectrum from many start values in one call - fit_multistart, the order of the starts, its rows and how to pick the best.
tags:
  - API
  - Python
---

# Multi-start fit

`fit_multistart` fits the same data from many start values in one call. Use it when a fit may have several minima, or to see
whether a result depends on where it started. It is imported from `spectrafit_core.multistart`.

## Example

```python
import numpy as np
from spectrafit_core import FitGraph, FitOptions, FitResult, MeasurementData, describe, gaussian
from spectrafit_core.multistart import fit_multistart

x = np.linspace(-5.0, 5.0, 201)
rng = np.random.default_rng(3)
y = 2.0 * np.exp(-0.5 * ((x - 1.0) / 0.6) ** 2) + rng.normal(0.0, 0.02, x.size)
data = MeasurementData(x=x, y=y)
graph = FitGraph(nodes=[gaussian("peak", amplitude=1.0, center=0.0, sigma=1.0)])

print(describe(graph, [x.size]).free_order)  # the columns of the starts
starts = [[1.0, center, 0.5] for center in (-4.0, -2.0, 0.0, 2.0)]
found = fit_multistart(graph, starts, data, FitOptions(solver="lm"))

good = [row for row in found.rows if isinstance(row, FitResult) and row.success]
best = min(good, key=lambda row: row.aic)
print(round(best.parameters["peak.center"].value, 2))
```

## What to rely on

- **The columns of `starts`** are the free parameters in the order of `describe(...).free_order`, which is also
  `result.covariance_param_order` of a fit. The result repeats them as `free_keys`. Fixed and tied parameters have no column.
- **One row per start, in the order of the starts.** Row `i` equals the single fit from start `i` bit for bit, at any number of
  threads.
- **A start that fails does not stop the rest.** Its row is a `MultistartRowError` with `index` and `message`. A fit that ran
  but did not converge is a normal result with `success=False`, so check both.
- **Compare `aic`**, which ranks the rows for every noise model. `chi2` leaves out datasets whose noise level is estimated beside
  others with `sigma`.
- **Less data back.** `compact=True` leaves out `residuals`, `init_fit`, `components` and `dataset_slices`.

## API

::: spectrafit_core.multistart.fit_multistart
::: spectrafit_core.multistart.MultistartResult
::: spectrafit_core.multistart.MultistartRowError
