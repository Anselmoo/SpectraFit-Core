---
icon: lucide/activity
description: Fit an invented iron K edge with an edge, a white line and a weak pre-edge peak, and give the area of the weak peak with its error.
tags:
  - Models
  - Validation
---

# An iron K edge

**Question.** A weak peak sits before an absorption edge. How large is its area, and how sure is that?

**Answer.** The area is 0.157 ± 0.004. The data were made with 0.158.

--8<-- "docs/includes/example-iron-k-edge.generated.txt"

## What to watch for

- **Fit the edge together with the peak.** The slow tail of the [arctan step](../../reference/models/index.md#arctan_step)
  reaches far below the edge. If you subtract a background first, its error is missing from your result.
- **Give every width a lower bound.** A Gaussian with the width −0.9 is the same curve as one with 0.9, so
  a free fit can end at either. `sigma_min=0` rules out the first.
- **Height and width depend on each other.** The area needs their covariance, not only their two errors. The
  last block of the code shows how.
- **Measure closely where the spectrum changes.** Here the steps are 0.25 eV around the edge and 1 eV elsewhere.

## Code

Make the data. Replace this block with your own `x`, `y` and noise.

```python
--8<-- "docs/examples/iron-k-edge/example.py:data"
```

Fit edge, line, peak and background together.

```python
--8<-- "docs/examples/iron-k-edge/example.py:fit"
```

Compute the area of the weak peak and its error.

```python
--8<-- "docs/examples/iron-k-edge/example.py:area"
```
