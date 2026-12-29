"""Two overlapping Raman lines, invented: one line or two?"""

# --8<-- [start:data]
import numpy as np
from spectrafit_core import MeasurementData, compose, constant, fit, lorentzian

x = np.linspace(1020, 1160, 201)  # Raman shift in cm⁻¹
noise = 12.0  # counts


def line(amplitude, center, half_width):
    """A Lorentzian line."""
    return amplitude / (1 + ((x - center) / half_width) ** 2)


rng = np.random.default_rng(7)
y = 100 + line(900, 1080, 7) + line(520, 1094, 8) + rng.normal(0, noise, x.size)
data = MeasurementData(x=x, y=y, sigma=np.full(x.size, noise))
# --8<-- [end:data]

# --8<-- [start:one]
one = fit(
    compose(
        [
            lorentzian("line", amplitude=900, center=1085, sigma=10),
            constant("background", c=100),
        ],
    ).build(),
    data,
)
print(f"one line:  r² = {one.r_squared:.4f}, reduced χ² = {one.reduced_chi2:.1f}")
# --8<-- [end:one]

# --8<-- [start:two]
two = fit(
    compose(
        [
            lorentzian("left", amplitude=800, center=1078, sigma=6),
            lorentzian("right", amplitude=400, center=1097, sigma=6),
            constant("background", c=100),
        ],
    ).build(),
    data,
)
print(f"two lines: r² = {two.r_squared:.4f}, reduced χ² = {two.reduced_chi2:.1f}")
for name, p in two.parameters.items():
    print(f"{name:16} {p.value:8.2f} ± {p.stderr:.2f}")
# --8<-- [end:two]

if __name__ == "__main__":
    import json

    true = {
        "left.amplitude": 900,
        "left.center": 1080,
        "left.sigma": 7,
        "right.amplitude": 520,
        "right.center": 1094,
        "right.sigma": 8,
        "background.c": 100,
    }
    found = {name: two.parameters[name] for name in true}
    print(
        json.dumps(
            {
                "true": true,
                "fit": {name: p.value for name, p in found.items()},
                "error": {name: p.stderr for name, p in found.items()},
            },
        ),
    )
