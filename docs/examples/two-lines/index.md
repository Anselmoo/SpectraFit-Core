---
icon: lucide/chart-spline
description: Fit a Raman spectrum with a shoulder, first with one line and then with two, and let the residuals decide.
tags:
  - Models
  - Validation
---

# Two overlapping lines

**Question.** A Raman spectrum has a maximum with a shoulder. Is that one line or two, and where are they?

**Answer.** Two lines, at 1080.1 and 1094.2 cm⁻¹. The data were made with 1080 and 1094.

--8<-- "docs/includes/example-two-lines.generated.txt"

## How to decide

- **Look at the residuals first.** The fit with one line has an r² of 0.96, which sounds good. Its
  residuals still swing in a wave. Noise does not do that.
- **Reduced $\chi^2$ says the same in one number.** It should be close to 1 when you know the noise. One
  line gives 23, two lines give 0.8.
- **Stop when the residuals are even.** A third line would lower $\chi^2$ a little more, but it would
  describe noise.

## With your own data

- Give the noise of your data as `sigma`. For counts, the square root of the counts is good enough if every point has
  many. With few, leave out `sigma` and set [`objective="poisson"`](../../how-to/choosing-a-solver.md#noise).
- Put the start value of each `center` where you see the line or the shoulder.
- Another line shape? Every one is in the [function catalogue](../../reference/models/index.md).

## Code

Make the data. Replace this block with your own `x`, `y` and noise.

```python
--8<-- "docs/examples/two-lines/example.py:data"
```

Fit one line on a constant background.

```python
--8<-- "docs/examples/two-lines/example.py:one"
```

Fit two lines and print every value with its standard error.

```python
--8<-- "docs/examples/two-lines/example.py:two"
```
