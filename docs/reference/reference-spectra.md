---
icon: lucide/blend
description: Fit a spectrum as a weighted sum of measured reference spectra, and align spectra to a reference.
tags:
  - API
  - Python
---

# Reference spectra

A measured spectrum can be a model: a `reference` node carries its points as a
[`ReferenceTable`](python/core-api.md) and has the parameters `amplitude` and `shift`
([formula and limits](models/index.md#measured-reference-curve)).

## Linear combination fit

`fit_lcf` finds the weights with which reference spectra add up to a spectrum. No weight is negative, and by
default they add up to one.

```python
import numpy as np
from spectrafit_core import MeasurementData, ReferenceTable
from spectrafit_core.lcf import fit_lcf, weight_errors


def edge(energy, position):
    return 0.5 + np.arctan(2.0 * (energy - position)) / np.pi


wide = np.linspace(-5.0, 25.0, 301)
references = {
    "metal": ReferenceTable(x=wide, y=edge(wide, 8.0)),
    "oxide": ReferenceTable(x=wide, y=edge(wide, 11.0)),
}

energy = np.linspace(0.0, 20.0, 201)
noise = np.random.default_rng(1).normal(0.0, 0.01, energy.size)
spectrum = 0.7 * edge(energy, 8.0) + 0.3 * edge(energy, 11.0) + noise
data = MeasurementData(x=energy, y=spectrum, sigma=np.full(energy.size, 0.01))

result = fit_lcf(data, references)
errors = weight_errors(result)
for name in references:
    print(name, round(result.parameters[f"{name}.amplitude"].value, 2), errors[name])
```

- **Fixed shifts are solved exactly**, by the solver `"nnls"`, without start values.
- **The sum is a visible tie.** One weight is `1 - ` the others. `result.parameters[...].expr` shows which one: the
  largest.
- **A weight at 0 has no standard error.** The errors of the others then hold with that
  reference left out. They are smaller than the errors of a fit in which it is free, so do not read them as
  proof that the reference is absent.
- **References that cannot be told apart**, such as the same one given twice, have no standard error, and then
  `weight_errors` gives none for the tied weight either.
- **Shifts.** `shift="shared"` fits one shift for all references, `shift="free"` one each. Every table must reach
  further than the spectrum by the largest shift. Limit it with `max_shift`.
- **Noise of the references does not count.** The tables are taken as exact.

::: spectrafit_core.lcf.fit_lcf
::: spectrafit_core.lcf.weight_errors
::: spectrafit_core.lcf.lcf_graph

## Alignment

`align` fits how far a spectrum is shifted against a reference, together with a factor and, if asked for, a
constant offset. `align_batch` does the same for many spectra in one call.

```python
import numpy as np
from spectrafit_core import MeasurementData, ReferenceTable
from spectrafit_core.align import AlignModel, align_batch


def line(x):
    return np.exp(-0.5 * ((x - 5.0) / 0.4) ** 2)


wide = np.linspace(-1.0, 11.0, 601)
table = ReferenceTable(x=wide, y=line(wide))

x = np.linspace(0.0, 10.0, 501)
rng = np.random.default_rng(2)
scans = [
    MeasurementData(x=x, y=2.0 * line(x - shift) + rng.normal(0.0, 0.02, x.size))
    for shift in (-0.3, 0.007, 0.25)
]
for result in align_batch(scans, table, AlignModel(offset=True)):
    shift = result.parameters["reference.shift"]
    print(f"{shift.value:.4f} +- {shift.stderr:.4f}")
```

- **A positive shift** means that the spectrum lies at higher $x$ than the reference.
- **The start is found for you**, at the shift with the smallest weighted residual sum of the model you ask for: points
  with a large `sigma` count little, masked points and gaps not at all, and with `scale=False` the height counts.
  A search with too many shifts is an error that says so; `max_shift` limits it.
- **Mask points that should not count**, and do not give them a very large `sigma`. When a few of thousands of points have nearly all
  the weight, too many shifts can stay possible, and the alignment is refused with an error. At most 8192 places are
  followed, and from 137 points in use on fewer: about 1.1 million divided by the number of points.
- **Upside down is not found.** Only a factor above 0 is looked for, and a spectrum that is the reference turned
  upside down ends at a wrong shift, also with `success=True`. Change the sign of the reference for it. In a graph of your
  own with `fit_batch(..., align=...)` bounds of `amplitude` that include positive values have the same effect; an upper bound
  of 0 or a fixed negative `amplitude` finds it.
- **Other nodes are not looked at.** `fit_batch(..., align=...)` searches with the reference and the `constant` nodes alone.
  Another node about as large as the reference, such as a line, a slope, a background or a second reference, can lead it to a
  wrong shift without a warning. Give the shift narrow bounds then, or a start value of your own without `align`.
- **The shift is a fitted parameter**, so it can be a fraction of a grid step and has a standard error. The
  noise of the reference is not part of that error.
- **Room to move.** The reference must reach further than the spectrum on both sides. For one on the same grid set
  `AlignModel(max_shift=...)`: the points of the spectrum closer than that to an end are then left out of the fit, and
  `best_fit` means nothing at them.
- **Do not set `extrapolate=True` for a measured reference; set `max_shift` instead.** Outside the table the curve follows
  the noise of its last points, and a shift far from the right one can then fit best, with `success=True`. With
  `extrapolate=True` no points are left out, so `max_shift` does not help there beyond limiting the shift.
- **One bad spectrum does not stop the rest.** It gives a `BatchItemError` at its place, as in a
  [batch fit](batch-fit.md).
- **More threads speed up the fits, not the whole call.** `align_batch` checks the input and builds the results in Python on
  one thread. With 1000 spectra of 1000 points, 4 threads made the fits 3.3 times as fast as one thread and the whole
  call 1.7 times.

::: spectrafit_core.align.align
::: spectrafit_core.align.align_batch
::: spectrafit_core.align.AlignModel
