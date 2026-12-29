---
icon: lucide/layers
description: Fit many independent spectra with the same model in one call - fit_batch, its outcomes, errors and threads.
tags:
  - API
  - Python
---

# Batch fit

`fit_batch` fits many spectra with the same model, each on its own, in one call.

!!! note "Not the joint fit"
    `fit(graph, [a, b, c])` fits **one** model to all datasets together and returns one result.
    `fit_batch(graph, [a, b, c])` runs **three separate fits** and returns three outcomes, in input
    order.

!!! note "Not a multi-start fit"
    [`fit_multistart`](multistart.md) fits **one** spectrum from many start values.

## Example

```python
import numpy as np
from spectrafit_core import FitOptions, MeasurementData, compose, constant, gaussian
from spectrafit_core.batch import BatchItemError, fit_batch

x = np.linspace(-5.0, 5.0, 201)
rng = np.random.default_rng(7)
spectra = [
    MeasurementData(
        x=x.tolist(),
        y=(height * np.exp(-0.5 * x**2) + 0.1 + rng.normal(0.0, 0.02, x.size)).tolist(),
    )
    for height in (1.0, 2.0, 3.0)
]

graph = compose(
    [
        gaussian("peak", amplitude=1.5, center=0.2, sigma=1.2),
        constant("background", c=0.0),
    ]
).build()

for outcome in fit_batch(graph, spectra, FitOptions(solver="lm"), threads=2):
    if isinstance(outcome, BatchItemError):
        print(outcome.index, "failed:", outcome.message)
    else:
        print(round(outcome.parameters["peak.amplitude"].value, 2))
```

## What to rely on

- **Same numbers as single fits.** Each outcome equals `fit(graph, spectrum, options)` bit for bit, at any
  number of threads. With `solver="global"` and no `seed`, every spectrum draws its own seed, recorded in
  that outcome's `rng`.
- **One bad spectrum does not stop the rest.** A fit that raises gives a `BatchItemError` at its position, with its `index`
  and `message` and the `kind`, `node` and `param` that the error of the single fit has. A spectrum without points is such an
  error, `kind="empty_data"`. A fit that runs but does not converge is a normal result with
  `success=False`, so check both.
- **Errors in the shared input.** An option of the wrong type, spectra with different numbers of x-dimensions or with
  another number than the model reads, or a graph that cannot be fitted, such as one with a missing parameter, without
  nodes or with a `dataset_index` above 0, raises
  once for the whole call, before any fit. An unknown solver name is reported as the error of every row instead.
- **Spectra may have different lengths**, but must have the same number of x-dimensions.
- **Threads.** The batch works on several spectra at once and runs each fit on one thread. `threads` sets the
  number for this call; `None` uses the engine's default pool.
- **Processes.** `multiprocessing` also works with the start method `fork` after earlier fits: the child starts threads
  of its own. If other threads fit while the process forks, make one fit before you start them. Since 3.12, Python
  itself warns about a `fork` in a process with several threads.
- **Less data back.** `compact=True` leaves out `residuals`, `init_fit`, `components` and `dataset_slices`.
  Every other field stays the same to the last bit.

## API

::: spectrafit_core.batch.fit_batch
::: spectrafit_core.batch.BatchItemError
