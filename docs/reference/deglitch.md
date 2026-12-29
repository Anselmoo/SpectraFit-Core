---
icon: lucide/zap-off
description: Find single glitches in many spectra with one call - the window, the threshold, the noise floor, errors and threads.
tags:
  - API
  - Python
---

# Python: deglitch

`deglitch_batch` finds points that lie far off the median of their neighbours, such as the spikes of a
cosmic ray or of a lost beam, in many spectra at once. It returns flags and changes nothing; use them as
the mask of a fit.

```python
import numpy as np
from spectrafit_core import MeasurementData
from spectrafit_core.deglitch import DeglitchSpec, deglitch_batch

x = np.linspace(7100.0, 7200.0, 501)
y = np.random.default_rng(1).normal(0.0, 0.01, x.size)
y[200] += 1.0

(result,) = deglitch_batch([x], [y], None, DeglitchSpec(window_x=2.0))
np.flatnonzero(result.flags)  # [200]

MeasurementData(x=x.tolist(), y=y.tolist(), mask=result.flags.tolist())
```

## What to rely on

- **The window is in units of the axis.** `window_x=2.0` above holds the points up to 1.0 away on each side, however
  many they are, so an axis with uneven steps is handled as well as an even one. It may descend.
- **A point is not its own neighbour**, and neither is a point that is excluded or not finite. Those are never flagged.
  Points are excluded by the argument `excluded`; an array with masked points is refused.
- **Few neighbours, no judgement.** A point with fewer than `min_neighbours` usable neighbours is not flagged. That
  concerns the ends of a spectrum and wide gaps.
- **A noise floor of the whole spectrum.** It comes from the differences of consecutive usable points, and the scale of no
  window is taken as smaller. Neighbours that happen to be almost equal therefore flag nothing.
- **One bad spectrum does not stop the rest.** It has an `error` with a `kind` and a `message` in place of the flags, for
  example `zero_noise_floor` for data without any scatter.
- **Threads.** The spectra are spread over `threads` workers. The result is the same to the last bit at any number.

The time grows with the number of points in a window, since each window is searched for its medians. A narrow line that
is only a point or two wide looks like a glitch; choose `k_mad` and `window_x` so that your lines are not flagged.

::: spectrafit_core.deglitch
