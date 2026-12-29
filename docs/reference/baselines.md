---
icon: lucide/chart-spline
description: Seven baselines that need no model of the peaks - which one to choose, their settings, how to see whether a fit converged, and their limits.
tags:
  - API
  - Python
---

# Python: baselines

`baseline` calculates a smooth curve below the peaks of a spectrum. The type of the settings chooses the method.

```python
import numpy as np
from spectrafit_core.baselines import Arpls, baseline

x = np.linspace(0.0, 10.0, 1000)
rng = np.random.default_rng(1)
y = 5.0 + 0.2 * x + 10.0 * np.exp(-0.5 * ((x - 5.0) / 0.2) ** 2) + rng.normal(0.0, 0.05, x.size)

found = baseline(y, Arpls(lam=1e6))
found.stop  # "converged"
corrected = y - found.values
```

!!! note "Fit a simple background together with the peaks"
    A baseline that is taken off first is not known to the fit, so its uncertainty is missing in every standard error. If a
    constant, a line, a polynomial or a spline describes the background, add it to the graph instead.

## Which method

| Settings | Baseline | Constant 0 | $50\sigma$ | $1000\sigma$ | Main setting |
|---|---|---|---|---|---|
| `Arpls` | smooth curve | $0.1\sigma$ | $0.1\sigma$ | $0.1\sigma$ | `lam` |
| `Asls` | smooth curve | $1.7\sigma$ | $1.7\sigma$ | $1.7\sigma$ | `lam`, `p` |
| `Airpls` | smooth curve | $2.7\sigma$ | $1.3\sigma$ | $0.0\sigma$ | `lam` |
| `Modpoly` | polynomial | $2.4\sigma$ | $1.3\sigma$ | $0.4\sigma$ | `degree` |
| `Snip` | clipped data | $2.4\sigma$ | $2.4\sigma$ | $2.4\sigma$ | `half_window` |
| `RollingBall` | mean of the opening | $2.0\sigma$ | $2.0\sigma$ | $2.0\sigma$ | `half_window` |
| `Morphological` | clipped opening, in steps | $2.2\sigma$ | $2.2\sigma$ | $2.2\sigma$ | `half_window` |

The three columns in the middle say how far the baseline lies below the middle of the noise, on average over 1000 points. The
data are a constant of 0, $50\sigma$ or $1000\sigma$ with white noise of standard deviation $\sigma$; the settings are the
defaults and a half window of 40.

- Only `Arpls` takes the noise into account.
- `Airpls` and `Modpoly` depend on the constant: they stop when the change is small against the size of `y`. On a
  high constant they stop early, and `Airpls` may stop after a fit or two that still go through the peaks. A smaller `tol`
  makes them go on.

`lam` grows with the fourth power of the number of points across a structure: for the same curve on twice as many points
take 16 times the value. `half_window` is in points and has to be about the width of the widest peak.

## What to rely on

- **The end of the fits is reported.** `stop` is `converged`, `max_iterations` or `no_points_below`; the baseline is that of the last
  fit in each case. Methods without a repeated fit give `direct`.
- **The points count as evenly spaced.** Only `Modpoly` reads an axis, `baseline(y, Modpoly(), x=x)`. The others refuse one,
  so that uneven data are not treated as even without a word.
- **Every value has to be finite.** There is no mask, and a NumPy array with masked points is refused; fill or cut gaps before.
- **A large `lam` costs no digits, up to a limit.** The equations of a smooth curve lose digits as `lam` grows, so they are
  solved with about 32 of them. The defaults at 1000 points, scaled to 100000, are $10^{14}$ and far from the limit, which is
  near $10^{20}$ for `Asls` and higher for equal weights. It is lower if the points that count lie close together. Beyond it there is an
  `EngineError`, not a wrong curve.
- **Digits.** A smooth curve is good to a part of its largest value. Where a baseline crosses 0, the relative error is larger
  there.

::: spectrafit_core.baselines
