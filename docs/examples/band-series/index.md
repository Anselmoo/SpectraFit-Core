---
icon: lucide/layers-2
description: Fit six invented UV/Vis spectra together with shared band positions and widths, then get a lifetime from the band heights.
tags:
  - Models
  - Validation
---

# A series of UV/Vis spectra

**Question.** Substance A turns into substance B. How long does A live?

**Answer.** 20.05 ± 0.04 minutes. The data were made with 20.

--8<-- "docs/includes/example-band-series.generated.txt"

## Why one joint fit

- **The bands do not move, only their heights change.** Shared positions and widths use all six spectra at
  once, so they are found far more precisely than from a single spectrum.
- **It helps where a single fit says little.** In the first spectrum there is no band B, and a fit of it alone finds
  one in the noise. In the last one A has almost gone, and alone its position is known only to about 2 nm, not to 0.02.
- **The errors travel on.** The second fit uses the error of each height as its `sigma`, so a badly known
  height counts less.

Check the assumption first: if a band shifts during the series, shared positions give a wrong answer. You
would see it as a wave in the residuals.

## Code

Make the data. Replace this block with your own spectra, one `MeasurementData` for each.

```python
--8<-- "docs/examples/band-series/example.py:data"
```

Fit all spectra together. A shared value is there once, as `A_center`. A value of one spectrum has the number of
the spectrum in its name: `A_s0.amplitude` is the height in the first, `A_s1.amplitude` in the second.

```python
--8<-- "docs/examples/band-series/example.py:series"
```

Fit a decay to the heights of band A. With `beta` held at 1 the function is a plain exponential.

```python
--8<-- "docs/examples/band-series/example.py:decay"
```
