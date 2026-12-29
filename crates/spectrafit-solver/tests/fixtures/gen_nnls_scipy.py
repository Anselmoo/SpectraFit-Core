r"""Generate the SciPy reference of ``solver="nnls"``, ``nnls_scipy.csv``.

200 problems with 50 rows and 4 to 8 columns. The matrix and the right-hand side come from a
64-bit linear congruential generator, which ``nnls.rs`` repeats digit by digit, so the file
holds only the answers of ``scipy.optimize.nnls``. In every tenth problem the last two columns
are almost the same.

Run from the repository root:

    uv run --with scipy python crates/spectrafit-solver/tests/fixtures/gen_nnls_scipy.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.optimize import nnls

ROWS = 50


class Uniform:
    """Numbers in $[0, 1)$ from the high half of the state."""

    def __init__(self, seed: int) -> None:
        """Start at the seed."""
        self.state = seed

    def __call__(self) -> float:
        """Return the next number."""
        self.state = (self.state * 6364136223846793005 + 1442695040888963407) % 2**64
        return (self.state >> 32) / 2**32


def problem(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the matrix and the right-hand side of one problem."""
    uniform = Uniform(seed)
    columns = 4 + seed % 5
    a = np.zeros((ROWS, columns))
    for i in range(ROWS):
        for j in range(columns):
            a[i, j] = uniform()
        if seed % 10 == 0:
            a[i, -1] = a[i, -2] + 1e-7 * a[i, -1]
    weights = [2.0 * uniform() - 0.6 for _ in range(columns)]
    b = np.zeros(ROWS)
    for i in range(ROWS):
        for j in range(columns):
            b[i] += a[i, j] * weights[j]
        b[i] += 0.2 * uniform() - 0.1
    return a, b


def main() -> None:
    """Write the file."""
    lines = ["seed,columns,cond,residual_norm,weights"]
    for seed in range(200):
        a, b = problem(seed)
        weights, norm = nnls(a, b)
        fields = [repr(float(np.linalg.cond(a))), repr(float(np.linalg.norm(a @ weights - b)))]
        assert abs(norm - float(fields[1])) < 1e-13 * norm
        fields += [" ".join(repr(float(w)) for w in weights)]
        lines.append(",".join([str(seed), str(a.shape[1]), *fields]))
    Path(__file__).with_name("nnls_scipy.csv").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
