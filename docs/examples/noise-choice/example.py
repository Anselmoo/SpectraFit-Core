"""How often a standard error covers the truth, for five ways to state the noise."""

# --8<-- [start:all]
import numpy as np
from spectrafit_core import BandedNoise, MeasurementData, compose, fit, gaussian

error = 0.05
x = np.linspace(0, 10, 100)
peak = gaussian("peak", amplitude=1.5, center=4.8, sigma=1.2, sigma_min=0)
model = compose([peak]).build()

# Interpolation half a step off: each new point is the mean of two neighbours.
mean = 0.5 * (np.eye(99, 100) + np.eye(99, 100, 1))
covariance = error**2 * mean @ mean.T
matrix = BandedNoise(bandwidth=1, diagonals=[np.diag(covariance, -d).tolist() for d in range(2)])
single = np.sqrt(np.diag(covariance))


def covers(data):
    """Whether the true width lies within one standard error of the fitted one."""
    width = fit(model, data).parameters["peak.sigma"]
    return abs(width.value - 1) < width.stderr


rng = np.random.default_rng(5)
hits = []
for _ in range(2000):
    y = 2 * np.exp(-0.5 * (x - 5) ** 2) + rng.normal(0, error, x.size)
    hits.append(
        (
            covers(MeasurementData(x=x, y=y, sigma=np.full(x.size, error))),
            covers(MeasurementData(x=x, y=y)),
            covers(MeasurementData(x=x, y=y, sigma=np.full(x.size, error / 2))),
            covers(MeasurementData(x=mean @ x, y=mean @ y, sigma=single)),
            covers(MeasurementData(x=mean @ x, y=mean @ y, noise=matrix)),
        ),
    )
coverage = 100 * np.mean(hits, axis=0)
# --8<-- [end:all]
