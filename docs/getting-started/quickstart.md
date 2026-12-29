---
icon: lucide/play
description: Fitting a single Gaussian peak to synthetic data in a few lines, then the curve on a finer grid and a saved result, with the public API only.
tags:
  - Models
  - Python
---

# Quickstart

!!! note "Prerequisite"
    This assumes `spectrafit-core` is already installed and importable — see
    [Installation](installation.md) first. If the import below raises
    `ModuleNotFoundError`, that's the step to go back to.

Fit a single Gaussian peak to synthetic data in a few lines. This example
uses only the public `spectrafit_core` API: the `gaussian()` node factory,
`compose()` to build a `FitGraph`, `MeasurementData` for the input, and
`fit()` to run the solver.

```python
import numpy as np
from spectrafit_core import MeasurementData, compose, fit, gaussian

# Synthetic "measured" data: a Gaussian peak plus a little noise.
x = np.linspace(-5, 5, 200)
y = 3.0 * np.exp(-0.5 * ((x - 0.5) / 1.2) ** 2) + np.random.default_rng(0).normal(
    0, 0.05, x.size
)

# Build the model graph: one Gaussian node with initial guesses.
graph = compose([gaussian("peak1", amplitude=1.0, center=0.0, sigma=1.0)]).build()

# Run the fit.
result = fit(graph, MeasurementData(x=x.tolist(), y=y.tolist()))

print(result.parameters)  # fitted amplitude/center/sigma, keyed "peak1.<param>"
print(result.r_squared)  # goodness of fit
```

## Expected output

The noise is drawn from a seeded generator (`default_rng(0)`), so this example
is deterministic. You should see these numbers to about 14 digits; the last ones depend on the machine:

```text
{'peak1.amplitude': ParameterResult(value=2.997594452290324, min=-inf, max=inf, vary=True,
                                    expr=None, scale=None, name='peak1.amplitude',
                                    stderr=0.00909249987508253, at_bound=None,
                                    stderr_reason=None, stderr_method=None),
 'peak1.center': ParameterResult(value=0.49756589193680784, ...,
                                 stderr=0.004211469158787861, ...),
 'peak1.sigma': ParameterResult(value=1.2024163241228947, ...,
                                stderr=0.004211511681961484, ...)}
0.9979075074894731
```

> The block above is reformatted for readability: `print` emits it as one long
> line, and dict ordering is an implementation detail — your keys may appear in a
> different order. The values are what matter, and they are reproducible: the
> example seeds its RNG.

The fit is worth reading against the data it was given. The synthetic peak was
built with amplitude 3.0, centre 0.5 and sigma 1.2, and the solver recovers
2.9976, 0.4976 and 1.2024 from initial guesses of 1.0, 0.0 and 1.0 — each within
about one standard error of the truth, in 7 iterations. The remaining difference
is the noise, not the solver: r² = 0.9979 against data carrying 0.05 of added
noise on a peak of height 3.

Every parameter comes back as a `ParameterResult` rather than a bare float, so
the bounds (`min`/`max`), whether it was fitted or held (`vary`), any tie
(`expr`), and its standard error travel with the value. When there is no standard
error, `stderr_reason` usually says why.

`fit()` returns a `FitResult` with the fitted parameters, uncertainties, and
goodness-of-fit statistics (`r_squared`, `chi2`, `reduced_chi2`, `aic`, `bic`,
…). For a variant that also returns the best-fit curve directly as a NumPy
array (skipping JSON round-tripping of per-point arrays), use `fit_fast()`
instead of `fit()`.

!!! tip "Start heights near the data"

    The start values here are close enough for a peak of height 3. For data in counts, start the
    heights at the size of the counts. With several peaks and heights about a thousand times too low, `"lm"`
    and `"trf"` can end in a wrong minimum and still report `success=True`; a low
    `r_squared` is the sign, mostly with the warning `parameter_unidentified`. Without bounds, `FitOptions(solver="auto")` solves for the
    heights of such peaks itself and does not need good ones to start from.

## Your own file: load, fit, plot

The library reads no files itself; NumPy does that. This example first writes a small file, so that it runs as it stands. With your own data
leave out that part and put the name of your file into `np.loadtxt`. The plot needs Matplotlib (`pip install matplotlib`).

```python
import matplotlib.pyplot as plt
import numpy as np
from spectrafit_core import MeasurementData, compose, constant, fit, gaussian

# A file to try it with: two columns, position and intensity.
rng = np.random.default_rng(1)
position = np.linspace(500, 540, 161)
intensity = 40 + 900 * np.exp(-0.5 * ((position - 521) / 3.5) ** 2)
intensity += rng.normal(0, 15, 161)
table = np.column_stack([position, intensity])
np.savetxt("spectrum.csv", table, delimiter=",", header="x,y")

# Load the file, fit one peak on a constant background, print the results.
x, y = np.loadtxt("spectrum.csv", delimiter=",", unpack=True)
top = y.argmax()
peak = gaussian("peak", amplitude=y[top], center=x[top], sigma=5, sigma_min=0)
model = compose([peak, constant("background", c=y.min())]).build()
spectrum = fit(model, MeasurementData(x=x, y=y))
for name, p in spectrum.parameters.items():
    print(f"{name}: {p.value:.2f} ± {p.stderr:.2f}")

# Plot the data and the fit.
plt.plot(x, y, ".", label="data")
plt.plot(x, spectrum.best_fit, label="fit")
plt.legend()
plt.savefig("fit.png")
```

```text
background.c: 38.30 ± 1.45
peak.amplitude: 900.69 ± 3.48
peak.center: 521.01 ± 0.01
peak.sigma: 3.50 ± 0.02
```

![The 161 points of the file and the fitted curve on top of them](../images/quickstart-fit.png){ width=1050 height=600 loading=lazy }

A header line is skipped if it starts with `#`, as in this file. For other files give `skiprows=1`, and
`delimiter=None` for columns separated by spaces or tabs.

## The curve on a finer grid

`result.best_fit` holds the curve at the measured points. For a smooth line in a plot, evaluate the
model with the fitted values on a grid of your own:

```python
from spectrafit_core import evaluate

grid = np.linspace(-5, 5, 1001)
curve = evaluate(graph, result.parameters, MeasurementData(x=grid, y=np.zeros_like(grid)))
```

`evaluate` reads only the `x` of the data, so the zeros in `y` have no effect. `evaluate_components` takes the same
arguments and returns the curve of each node. For one dataset of a joint fit give both the number of the dataset, such as
`dataset=0`. For the curve with a confidence band use [`bands`](../reference/python/core-api.md#bands-of-a-fitted-curve):

```python
from spectrafit_core import bands

band = bands(graph, result, grid, level=0.95)
low, high = band.confidence  # the edges around band.curve
```

## Save and load a result

```python
from pathlib import Path

from spectrafit_core import FitGraph, FitResult

Path("fit.json").write_text(result.model_dump_json())
Path("graph.json").write_text(graph.model_dump_json())

loaded = FitResult.model_validate_json(Path("fit.json").read_text())
same_graph = FitGraph.model_validate_json(Path("graph.json").read_text())
print(loaded.parameters["peak1.center"].value)
```

The result does not contain the graph, so save both if you want to evaluate or fit again. Use
`model_dump_json()` and not `json.dumps(result.model_dump(mode="json"))`: a parameter without bounds would
become `-Infinity`, which is not valid JSON
(see [Wire compatibility](../reference/wire-compatibility.md#writing-json-from-python)).

## Next steps

What a fit can raise, and what to catch, is on [Handling errors](../how-to/handling-errors.md).

This example is deliberately minimal — one peak, default solver, no bounds
or ties. For multi-peak fits, bounds, shared/tied parameters, alternative
solvers, and 2D/N-D data, see the [tutorial gallery](../tutorials/gallery/index.md).
