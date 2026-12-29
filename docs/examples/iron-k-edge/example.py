"""An iron K edge, invented: edge, white line and a weak peak before the edge."""

# --8<-- [start:data]
import numpy as np
from spectrafit_core import MeasurementData, arctan_step, compose, constant, fit, gaussian

# Close steps where the spectrum changes, wide steps elsewhere. Energy in eV.
x = np.concatenate(
    [np.arange(7090, 7108, 1.0), np.arange(7108, 7135, 0.25), np.arange(7135, 7181, 1.0)],
)
noise = 0.003


def peak(amplitude, center, sigma):
    """A Gaussian peak."""
    return amplitude * np.exp(-0.5 * ((x - center) / sigma) ** 2)


edge = 0.5 + np.arctan((x - 7122) / 1.5) / np.pi
rng = np.random.default_rng(11)
y = 0.04 + edge + peak(0.07, 7113.5, 0.9) + peak(0.5, 7127.5, 2.2)
y = y + rng.normal(0, noise, x.size)
data = MeasurementData(x=x, y=y, sigma=np.full(x.size, noise))
# --8<-- [end:data]

# --8<-- [start:fit]
graph = compose(
    [
        arctan_step("edge", amplitude=0.9, center=7120, sigma=2, sigma_min=0),
        gaussian("white_line", amplitude=0.3, center=7128, sigma=3, sigma_min=0),
        gaussian("pre_edge", amplitude=0.05, center=7113, sigma=1.5, sigma_min=0),
        constant("background", c=0),
    ],
).build()
result = fit(graph, data)
for name, p in result.parameters.items():
    print(f"{name:21} {p.value:9.4f} ± {p.stderr:.4f}")
# --8<-- [end:fit]

# --8<-- [start:area]
# Area of the small peak: height · width · √(2π). Height and width are not independent,
# so the error needs their covariance.
order = result.covariance_param_order
i, j = order.index("pre_edge.amplitude"), order.index("pre_edge.sigma")
height, width = (result.parameters[order[k]].value for k in (i, j))
slope = np.sqrt(2 * np.pi) * np.array([width, height])
block = np.array([[result.covariance[a][b] for b in (i, j)] for a in (i, j)])
area = np.sqrt(2 * np.pi) * height * width
area_error = np.sqrt(slope @ block @ slope)
print(f"area before the edge  {area:.4f} ± {area_error:.4f}")
# --8<-- [end:area]

if __name__ == "__main__":
    import json

    true = {
        "edge.amplitude": 1.0,
        "edge.center": 7122,
        "edge.sigma": 1.5,
        "white_line.amplitude": 0.5,
        "white_line.center": 7127.5,
        "white_line.sigma": 2.2,
        "pre_edge.amplitude": 0.07,
        "pre_edge.center": 7113.5,
        "pre_edge.sigma": 0.9,
        "background.c": 0.04,
    }
    found = {name: result.parameters[name] for name in true}
    value = {name: p.value for name, p in found.items()} | {"area": float(area)}
    error = {name: p.stderr for name, p in found.items()} | {"area": float(area_error)}
    true["area"] = 0.07 * 0.9 * float(np.sqrt(2 * np.pi))
    print(json.dumps({"true": true, "fit": value, "error": error}))
