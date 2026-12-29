"""Simulated measurements that show which solver, or which setting for counts, fits which data."""

# --8<-- [start:shared]
import numpy as np
from spectrafit_core import FitOptions, MeasurementData, compose, constant, fit, gaussian


def peak(x, height, center, sigma):
    """A Gaussian peak."""
    return height * np.exp(-0.5 * ((x - center) / sigma) ** 2)


# --8<-- [end:shared]

# --8<-- [start:seen]
# Three peaks that you can see: start each near its top.
rng = np.random.default_rng(3)
x1 = np.linspace(0, 100, 251)
y1 = 50 + peak(x1, 900, 32, 4) + peak(x1, 500, 48, 5) + peak(x1, 700, 72, 4)
y1 += rng.normal(0, 15, x1.size)
seen_model = compose(
    [
        gaussian("a", amplitude=800, center=30, sigma=5),
        gaussian("b", amplitude=400, center=51, sigma=5),
        gaussian("c", amplitude=800, center=74, sigma=5),
        constant("background", c=30),
    ],
).build()
seen = fit(seen_model, MeasurementData(x=x1, y=y1), FitOptions(solver="auto"))
# --8<-- [end:seen]

# --8<-- [start:outliers]
# Ten of 121 points are far off.
rng = np.random.default_rng(7)
x2 = np.linspace(0, 100, 121)
y2 = 200 + peak(x2, 1000, 50, 8) + rng.normal(0, 25, x2.size)
spikes = rng.choice(x2.size, 10, replace=False)
y2[spikes] += rng.uniform(500, 1200, 10)
model = compose(
    [gaussian("peak", amplitude=800, center=47, sigma=10), constant("background", c=100)],
).build()
data = MeasurementData(x=x2, y=y2)
outliers = {name: fit(model, data, FitOptions(solver=name)) for name in ("auto", "irls:bisquare")}
# --8<-- [end:outliers]

# --8<-- [start:place]
# Two peaks, but both start near 30: the large one at 70 has no start.
rng = np.random.default_rng(4)
x3 = np.linspace(0, 100, 251)
y3 = 50 + peak(x3, 300, 30, 3) + peak(x3, 1000, 70, 4) + rng.normal(0, 15, x3.size)
box = {
    "amplitude_min": 0,
    "amplitude_max": 2000,
    "center_min": 0,
    "center_max": 100,
    "sigma_min": 0.5,
    "sigma_max": 20,
}
place_model = compose(
    [
        gaussian("a", amplitude=600, center=25, sigma=4, **box),
        gaussian("b", amplitude=600, center=35, sigma=4, **box),
        constant("background", c=50),
    ],
).build()
data = MeasurementData(x=x3, y=y3)
place = {
    "auto": fit(place_model, data, FitOptions(solver="auto")),
    "global": fit(place_model, data, FitOptions(solver="global", seed=1)),
}
# --8<-- [end:place]

# --8<-- [start:heights]
# Three known bands, of which only two are in the sample: their places and widths are fixed.
rng = np.random.default_rng(5)
x4 = np.linspace(0, 100, 251)
bands = {"a": (35, 9), "b": (50, 7), "c": (68, 8)}
y4 = peak(x4, 800, *bands["a"]) + peak(x4, 450, *bands["c"]) + rng.normal(0, 15, x4.size)
nodes = [
    gaussian(name, amplitude=1, amplitude_min=0, center=center, sigma=sigma)
    for name, (center, sigma) in bands.items()
]
for node in nodes:
    for name in ("center", "sigma"):
        node.parameters[name].vary = False
heights = fit(compose(nodes).build(), MeasurementData(x=x4, y=y4), FitOptions(solver="nnls"))
# --8<-- [end:heights]

# --8<-- [start:counts]
# A peak of only 4 counts, measured 2000 times.
rng = np.random.default_rng(11)
x5 = np.linspace(0, 20, 81)
expected = 0.5 + peak(x5, 4, 10, 1.5)
model = compose(
    [
        gaussian(
            "peak",
            amplitude=3,
            center=10,
            sigma=1.5,
            amplitude_min=0,
            sigma_min=0.2,
            sigma_max=8,
        ),
        constant("background", c=0.5, c_min=0),
    ],
).build()


def area(result):
    """Area of the fitted peak in per cent of the true one."""
    height, width = (result.parameters[f"peak.{name}"].value for name in ("amplitude", "sigma"))
    return 100 * height * width / (4 * 1.5)


areas = []
for _ in range(2000):
    counts = rng.poisson(expected)
    plain = MeasurementData(x=x5, y=counts)
    root = MeasurementData(x=x5, y=counts, sigma=np.sqrt(np.maximum(counts, 1)))
    areas.append(
        (
            area(fit(model, root)),
            area(fit(model, plain)),
            area(fit(model, plain, FitOptions(objective="poisson"))),
        ),
    )
# --8<-- [end:counts]
