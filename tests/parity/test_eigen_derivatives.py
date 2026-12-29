r"""``spectrafit_core.eigen`` against 50-digit values, its definition and central differences.

``eigh_reference.json`` holds spectra of Lorentzian lines and level sums with their
derivatives, calculated without an eigen-decomposition: a sum of Lorentzians over the levels
is a matrix inverse, and a level sum the trace of a Lagrange polynomial of the matrix. Its generator
``gen_eigh_reference.py`` stands beside it and names the cases.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from pydantic import ValidationError
from spectrafit_core import SpecError
from spectrafit_core.eigen import EighOptions, eigh, line_spectrum

Matrix = npt.NDArray[np.complex128]

_ROOT = Path(__file__).parents[2]
_TABLE = _ROOT / "crates/spectrafit-models/tests/data/eigh_reference.json"
_PAGE = _ROOT / "docs/reference/eigen-derivatives.md"
_OFF = EighOptions(cluster_tau_rel=0.0)


def _matrix(rows: dict[str, list[list[float]]]) -> Matrix:
    return np.array(rows["re"]) + 1j * np.array(rows["im"])


@cache
def _cases() -> dict[str, dict[str, Any]]:
    table = json.loads(_TABLE.read_text(encoding="utf-8"))["cases"]
    for case in table:
        case["matrix"] = _matrix(case["matrix"])
        case["observable"] = _matrix(case["observable"])
        case["directions"] = [_matrix(d) for d in case["directions"]]
        case["derivatives"] = np.array(case["derivatives"])
    return {case["name"]: case for case in table}


def _named(prefix: str) -> list[dict[str, Any]]:
    found = [c for name, c in _cases().items() if name.startswith(prefix)]
    assert found, prefix
    return found


def _spectrum(case: dict[str, Any], matrix: Matrix | None = None, **options: Any) -> Any:
    return line_spectrum(
        case["matrix"] if matrix is None else matrix,
        case["observable"],
        case["x"],
        width=case["width"],
        directions=case["directions"],
        **options,
    )


def _error(got: npt.NDArray[np.float64], want: npt.NDArray[np.float64]) -> float:
    """Largest error relative to the largest entry; NaN when an entry is NaN."""
    return float(np.max(np.abs(got - want)) / np.max(np.abs(want)))


def _hermitian(rng: np.random.Generator, n: int) -> Matrix:
    z = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    return (z + z.conj().T) / 2


def test_the_bits_do_not_depend_on_the_number_of_threads() -> None:
    script = """
import hashlib, sys
import numpy as np
from spectrafit_core.eigen import eigh
for n in (8, 50, 500):
    rng = np.random.default_rng(n)
    z = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    r = eigh((z + z.conj().T) / 2)
    print(n, hashlib.sha256(r.values.tobytes() + r.vectors.tobytes()).hexdigest())
"""

    def run(threads: int) -> str:
        env = os.environ | {"RAYON_NUM_THREADS": str(threads)}
        done = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return done.stdout

    one = run(1)
    assert len(one.splitlines()) == 3
    assert one == run(8)


@pytest.mark.parametrize("n", [2, 3, 4, 8, 50])
def test_the_decomposition_gives_the_matrix_back(n: int) -> None:
    rng = np.random.default_rng(n)
    for _ in range(100):
        h = _hermitian(rng, n)
        r = eigh(h)
        u = r.vectors
        back = (u * r.values) @ u.conj().T
        assert np.linalg.norm(back - h) <= 1e-13 * np.linalg.norm(h)
        bound = 1e-14 if n <= 8 else 10 * n * np.finfo(float).eps
        assert np.linalg.norm(u.conj().T @ u - np.eye(n)) <= bound
        assert np.all(np.diff(r.values) >= 0)


def test_a_matrix_that_is_not_hermitian_is_refused() -> None:
    with pytest.raises(SpecError, match=r"not Hermitian: entry \(1, 0\)"):
        eigh([[1.0, 1.0 + 1e-3j], [0.0, 1.0]])
    with pytest.raises(SpecError, match="square matrix, got 2 x 3") as error:
        eigh(np.zeros((2, 3)))
    assert error.value.kind == "shape_mismatch"
    with pytest.raises(SpecError, match="expected a 2 x 2 matrix, got 3 x 3"):
        eigh(np.eye(2), [np.eye(3)])
    with pytest.raises(SpecError, match="square matrix, got 0 x 0"):
        eigh(np.zeros((0, 0)))
    with pytest.raises(ValueError, match="finite"):
        eigh([[float("nan")]])
    with pytest.raises(ValueError, match="1 dimensions"):
        eigh([1.0])
    with pytest.raises(SpecError, match="width must be positive"):
        line_spectrum(np.eye(2), np.eye(2), [0.0], width=0.0)
    with pytest.raises(ValidationError):
        EighOptions(cluster_tau_rel=-1.0)


@pytest.mark.parametrize("name", ["twofold", "threefold", "generic"])
def test_derivatives_at_degenerate_levels(name: str) -> None:
    case = _cases()[name]
    got = _spectrum(case)
    assert _error(got.values, np.array(case["spectrum"])) < 1e-13
    assert _error(got.derivatives, case["derivatives"]) < 1e-12

    (dh,), h = case["directions"], 1e-6
    difference = (
        _spectrum(case, case["matrix"] + h * dh).values
        - _spectrum(case, case["matrix"] - h * dh).values
    ) / (2 * h)
    assert _error(got.derivatives[0], difference) <= 1e-6


@pytest.mark.parametrize("name", [n for n in _cases() if not n.startswith("splitting")])
def test_only_the_sum_over_a_cluster_has_a_derivative(name: str) -> None:
    case = _cases()[name]
    got = eigh(case["matrix"], case["directions"])
    assert got.clusters == tuple(tuple(c["levels"]) for c in case["clusters"])
    np.testing.assert_allclose(got.cluster_sums, [c["sum"] for c in case["clusters"]], atol=1e-13)
    want = np.array([c["derivatives"] for c in case["clusters"]]).T
    np.testing.assert_allclose(got.cluster_sum_derivatives, want, rtol=0, atol=1e-12)
    assert "values" in type(got).model_fields
    assert not [f for f in type(got).model_fields if "derivative" in f and "sum" not in f]


@pytest.mark.parametrize("case", _named("moessbauer"), ids=lambda c: c["name"])
def test_derivatives_of_a_moessbauer_spectrum(case: dict[str, Any]) -> None:
    """Field, quadrupole splitting and asymmetry; the step for the field at 0 is 1e-6 T."""
    got = _spectrum(case)
    levels = eigh(case["matrix"])
    if "B=0" in case["name"]:
        assert levels.clusters == ((0, 4), (4, 8))
    else:
        assert np.diff(levels.values).min() > 1e-3
    for dh, derivative, want in zip(
        case["directions"],
        got.derivatives,
        case["derivatives"],
        strict=True,
    ):
        difference = (
            _spectrum(case, case["matrix"] + 1e-6 * dh).values
            - _spectrum(case, case["matrix"] - 1e-6 * dh).values
        ) / 2e-6
        if np.abs(want).max() < 1e-30:
            # This polarisation does not see the asymmetry to first order.
            assert np.abs(derivative).max() < 1e-12
            assert np.abs(difference).max() < 1e-6
            continue
        assert _error(derivative, want) < 1e-12
        assert _error(derivative, difference) <= 1e-6


def test_without_clusters_a_degenerate_level_breaks_the_derivative() -> None:
    """The control: the comparison can fail."""
    for case in _named("moessbauer B=0"):
        broken = _spectrum(case, options=_OFF)
        assert len(broken.clusters) == 8
        assert not _error(broken.derivatives[0], case["derivatives"][0]) <= 1e-2


def _worst(tau: float) -> float:
    options = EighOptions(cluster_tau_rel=tau)
    return max(
        _error(_spectrum(c, options=options).derivatives, c["derivatives"])
        for c in _named("splitting")
    )


def test_the_table_of_cluster_bounds() -> None:
    """The documented errors are those of the engine, to a factor of three."""
    rows = re.findall(
        r"^\| \$10\^\{(-\d+)\}\$[^|]*\| \$([\d.]+) \\times 10\^\{(-\d+)\}\$ \|",
        _PAGE.read_text("utf-8"),
        re.MULTILINE,
    )
    assert [int(power) for power, _, _ in rows] == [-12, -10, -8, -6, -4]
    errors = {}
    for power, mantissa, exponent in rows:
        documented = float(f"{mantissa}e{exponent}")
        errors[int(power)] = _worst(float(f"1e{power}"))
        assert documented / 3 < errors[int(power)] < 3 * documented, power
    assert errors[-4] > 1e-6
    assert min(errors, key=lambda k: errors[k]) == -8
    assert EighOptions().cluster_tau_rel == 1e-8


def test_the_bound_in_use_is_part_of_the_result() -> None:
    h = np.diag([0.0, 1e-6, 1.0])
    default = eigh(h)
    assert (default.cluster_tau_rel, len(default.clusters)) == (1e-8, 3)
    wide = eigh(h, options=EighOptions(cluster_tau_rel=1e-5))
    assert (wide.cluster_tau_rel, wide.clusters) == (1e-5, ((0, 2), (2, 3)))
    spectrum = line_spectrum(h, np.eye(3), [0.0], width=0.1, options=_OFF)
    assert spectrum.cluster_tau_rel == 0.0


def test_a_gaussian_line() -> None:
    """One level: the spectrum is the line itself."""
    x = np.linspace(-1.0, 2.0, 7)
    got = line_spectrum([[0.5]], [[2.0]], x, width=0.4, shape="gaussian", directions=[[[3.0]]])
    u = (x - 0.5) / 0.4
    np.testing.assert_allclose(got.values, 2 * np.exp(-(u**2) / 2), rtol=1e-14)
    np.testing.assert_allclose(
        got.derivatives[0],
        6 * u / 0.4 * np.exp(-(u**2) / 2),
        rtol=1e-13,
        atol=1e-16,
    )
