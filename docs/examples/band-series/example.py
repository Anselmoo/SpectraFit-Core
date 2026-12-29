"""A series of UV/Vis spectra, invented: substance A turns into substance B."""

# --8<-- [start:data]
import numpy as np
from spectrafit_core import GlobalFitGraph, MeasurementData, compose, fit, gaussian, kww

wavelength = np.linspace(360, 640, 141)  # nm
minutes = np.array([0, 5, 10, 20, 40, 80])
noise = 0.004


def band(center, sigma):
    """A Gaussian band of height 1."""
    return np.exp(-0.5 * ((wavelength - center) / sigma) ** 2)


rng = np.random.default_rng(5)
spectra = []
for t in minutes:
    left = np.exp(-t / 20)  # share of A that is left; its lifetime is 20 min
    y = left * band(430, 22) + 0.8 * (1 - left) * band(500, 28)
    y = y + rng.normal(0, noise, wavelength.size)
    spectra.append(MeasurementData(x=wavelength, y=y, sigma=np.full(wavelength.size, noise)))
# --8<-- [end:data]

# --8<-- [start:series]
graph = GlobalFitGraph(
    global_nodes=[],
    local_nodes=[
        gaussian("A", amplitude=0.5, center=425, sigma=25),
        gaussian("B", amplitude=0.5, center=505, sigma=25),
    ],
    n_slices=len(spectra),
    shared_local_params=["center", "sigma"],
)
series = graph.fit(spectra)
for name in ("A_center", "A_sigma", "B_center", "B_sigma"):
    p = series.parameters[name]
    print(f"{name:12} {p.value:7.2f} ± {p.stderr:.2f}")
# --8<-- [end:series]

# --8<-- [start:decay]
heights = [series.parameters[f"A_s{i}.amplitude"] for i in range(len(minutes))]
decay = fit(
    compose([kww("A", amplitude=1, tau=10, beta=1, beta_vary=False)]).build(),
    MeasurementData(
        x=minutes,
        y=[p.value for p in heights],
        sigma=[p.stderr for p in heights],
    ),
)
lifetime = decay.parameters["A.tau"]
print(f"lifetime of A: {lifetime.value:.2f} ± {lifetime.stderr:.2f} min")
# --8<-- [end:decay]

if __name__ == "__main__":
    import json

    true = {
        "A_center": 430,
        "A_sigma": 22,
        "B_center": 500,
        "B_sigma": 28,
        "A.tau": 20,
        "A.amplitude": 1.0,
    }
    parameters = series.parameters | decay.parameters
    print(
        json.dumps(
            {
                "true": true,
                "fit": {name: parameters[name].value for name in true},
                "error": {name: parameters[name].stderr for name in true},
            },
        ),
    )
