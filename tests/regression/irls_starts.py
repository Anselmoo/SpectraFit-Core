r"""Random starts of the hard EELS fits, shared by the ``irls`` regression tests.

One draw per parameter in node order: centres uniform on $\pm 2$ eV of the default
within the bounds, two-sided parameters uniform within the bounds, open-sided ones
default $\times \exp(\mathcal{N}(0, 1))$, clipped. The bounded ``free`` and
``constrained`` models are those of ``test_lm_success_implies_stationary.py``.
``scripts/generate_irls_boundary_rule_units.py`` records the first 28 starts for the
rate test of the boundary rule in the solver crate.
"""

from __future__ import annotations

import numpy as np
from test_lm_success_implies_stationary import TABLE

SEED = 20261214
SOLVERS = ("irls:huber", "irls:bisquare", "irls:cauchy")
MODELS = ("free", "constrained")
CENTRE_HALF_WIDTH_EV = 2.0


def draw_starts(seed: int, n: int) -> list[dict[str, float]]:
    """``n`` starts in node order, one draw per parameter (see the module text)."""
    rng = np.random.default_rng(seed)
    starts = []
    for _ in range(n):
        start: dict[str, float] = {}
        for key, default, lower, upper in TABLE:
            if key.endswith(".center"):
                low = max(default - CENTRE_HALF_WIDTH_EV, lower)
                high = min(default + CENTRE_HALF_WIDTH_EV, upper)
                start[key] = float(rng.uniform(low, high))
            elif np.isfinite(lower) and np.isfinite(upper):
                start[key] = float(rng.uniform(lower, upper))
            else:
                start[key] = float(np.clip(default * np.exp(rng.normal(0.0, 1.0)), lower, upper))
        starts.append(start)
    return starts
