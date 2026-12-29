"""The heavier tail of the Doniach-Sunjic line lies at low ``x``."""

from __future__ import annotations

import numpy as np
from spectrafit_core import MeasurementData, compose, doniach_sunjic, evaluate


def test_the_low_x_tail_is_the_heavier_one() -> None:
    centre, sigma = 0.3, 0.7
    params = {"a.amplitude": 1.0, "a.center": centre, "a.sigma": sigma, "a.gamma": 0.2}
    node = doniach_sunjic("a", amplitude=1.0, center=centre, sigma=sigma, gamma=0.2)
    x = np.array([centre - 50.0 * sigma, centre + 50.0 * sigma])
    data = MeasurementData(x=x, y=np.zeros(2))
    below, above = evaluate(compose([node]).build(), params, data)
    assert below > above
