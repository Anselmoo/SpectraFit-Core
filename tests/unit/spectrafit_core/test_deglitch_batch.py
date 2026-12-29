r"""The native batch deglitch against a NumPy reference and cases worked out on paper.

The reference is ``deglitch_reference.py`` next to this file. Flags are compared one by one and the
noise floors bit for bit.
"""

from __future__ import annotations

import re
import sys
import threading
import time
import tomllib
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError
from spectrafit_core import _core
from spectrafit_core.deglitch import DeglitchResult, DeglitchSpec, deglitch_batch
from spectrafit_core.exceptions import ParseError, SpecificationError

from tests.unit.spectrafit_core import deglitch_reference as reference

type Spectrum = tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]

ROOT = Path(__file__).resolve().parents[3]
SEEDS = range(200)
KINDS = ("even", "uneven", "descending", "strongly uneven")


def _window(seed: int) -> float:
    """Ten mean steps, and four where the steps differ strongly."""
    return 4.0 if KINDS[seed % 4] == "strongly uneven" else 10.0


def _spectrum(seed: int) -> Spectrum:
    """White noise of standard deviation 1 with five spikes of 20, on one of four kinds of axis.

    Every tenth spectrum has points that are not finite and points that are excluded.
    """
    rng = np.random.default_rng(seed)
    n = int(rng.integers(500, 5001))
    match KINDS[seed % 4]:
        case "uneven":
            axis = np.cumsum(rng.uniform(0.5, 1.5, n))
        case "strongly uneven":
            axis = np.cumsum(rng.lognormal(0.0, 1.0, n))
        case "descending":
            axis = 7000.0 - np.arange(n, dtype=np.float64)
        case _:
            axis = np.arange(n, dtype=np.float64)
    values = rng.standard_normal(n)
    spikes = rng.choice(n, 5, replace=False)
    values[spikes] += 20.0 * rng.choice([-1.0, 1.0], 5)
    excluded = np.zeros(n, dtype=np.bool_)
    if seed % 10 == 7:
        values[rng.choice(n, 12, replace=False)] = np.nan
        values[rng.choice(n, 2, replace=False)] = np.inf
        excluded[rng.choice(n, 40, replace=False)] = True
        excluded[spikes[0]] = True
    return axis, values, excluded


def _hand_case(height: float) -> Spectrum:
    r"""Nine points worked out on paper, with a window of 4.

    For every height above 2 the differences are 1, -1, 1, h - 1, 1 - h, 1, -1, 1. Their
    median is 1 and so is the median of the absolute deviations from it, so the noise floor is
    $1.482602218505602 / \sqrt{2} = 1.0483581$. Point 4 has the neighbours 0, 1, 1, 0 with
    median 0.5 and a median deviation of 0.5, whose scale is below the floor. It is flagged
    when $h - 0.5 > 1.0483581\,k$: the bound is 5.24 for $k = 5$, 6.29 for 6 and 7.34 for 7.
    Points 0 and 8 have two neighbours and are not judged; the others are off by at most 1.
    """
    values = np.array([0.0, 1.0, 0.0, 1.0, height, 1.0, 0.0, 1.0, 0.0])
    return np.arange(9.0), values, np.zeros(9, dtype=np.bool_)


def _run(
    spectra: list[Spectrum],
    spec: DeglitchSpec,
    threads: int | None = None,
) -> list[DeglitchResult]:
    axes, values, excluded = (list(part) for part in zip(*spectra, strict=True))
    return deglitch_batch(axes, values, excluded, spec, threads=threads)


@pytest.fixture(scope="module")
def spectra() -> list[Spectrum]:
    return [_spectrum(seed) for seed in SEEDS]


@pytest.fixture(scope="module")
def results(spectra: list[Spectrum]) -> list[DeglitchResult]:
    """The engine's results, one call per window width, in the order of the seeds."""
    found: dict[int, DeglitchResult] = {}
    for width in (4.0, 10.0):
        seeds = [seed for seed in SEEDS if _window(seed) == width]
        batch = _run([spectra[seed] for seed in seeds], DeglitchSpec(window_x=width))
        found.update(zip(seeds, batch, strict=True))
    return [found[seed] for seed in SEEDS]


def test_equals_the_numpy_reference(spectra: list[Spectrum], results: list[DeglitchResult]) -> None:
    flagged = 0
    for seed, (spectrum, result) in enumerate(zip(spectra, results, strict=True)):
        flags, floor = reference.flag(*spectrum, window_x=_window(seed))
        assert result.error is None, seed
        assert result.flags is not None
        assert result.flags.dtype == np.bool_
        assert np.array_equal(result.flags, flags), seed
        assert result.noise_floor == floor, seed
        flagged += int(flags.sum())
    assert flagged >= 4 * len(spectra), "most of the five spikes of a spectrum are found"


@pytest.mark.parametrize("seed", range(1000, 1100))
def test_equals_the_numpy_reference_with_other_settings(seed: int) -> None:
    """Windows of 1 to 40 mean steps, small thresholds, ties, gaps and up to half of the points out."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(20, 400))
    axis = np.cumsum(rng.lognormal(0.0, rng.uniform(0.0, 1.5), n)) * rng.choice([-1.0, 1.0])
    values = rng.standard_normal(n)
    if seed % 3 == 0:
        values = np.round(values, 1)
    values[rng.random(n) < 0.03] = np.nan
    excluded = rng.random(n) < rng.uniform(0.0, 0.5)
    spec = DeglitchSpec(
        window_x=rng.uniform(1.0, 40.0) * np.ptp(axis) / (n - 1),
        k_mad=rng.uniform(1.0, 6.0),
        min_neighbours=rng.integers(2, 7),
    )
    (result,) = _run([(axis, values, excluded)], spec)
    flags, floor = reference.flag(axis, values, excluded, **spec.model_dump())
    assert np.array_equal(result.flags, flags)
    assert result.noise_floor == floor


@pytest.mark.parametrize(
    ("height", "k_mad", "expected"),
    [
        (20.0, 6.0, [4]),
        (7.3, 5.0, [4]),
        (7.3, 6.0, [4]),
        (7.3, 7.0, []),
        (6.2, 5.0, [4]),
        (6.2, 6.0, []),
        (6.2, 7.0, []),
    ],
)
def test_the_cases_worked_out_on_paper(height: float, k_mad: float, expected: list[int]) -> None:
    spec = DeglitchSpec(window_x=4.0, k_mad=k_mad, min_neighbours=3)
    (result,) = _run([_hand_case(height)], spec)
    assert result.flags is not None
    assert np.flatnonzero(result.flags).tolist() == expected
    assert result.noise_floor == pytest.approx(1.482602218505602 / 2.0**0.5, rel=1e-15)
    flags, _ = reference.flag(*_hand_case(height), window_x=4.0, k_mad=k_mad)
    assert np.flatnonzero(flags).tolist() == expected


def test_a_point_at_the_threshold_is_not_flagged() -> None:
    """The rule is "more than": with $k = 4$ the bound is a floating-point number and can be met."""
    spec = DeglitchSpec(window_x=4.0, k_mad=4.0)
    (result,) = _run([_hand_case(6.0)], spec)
    assert result.noise_floor is not None
    bound = 4.0 * result.noise_floor
    height = 0.5 + bound
    assert height - 0.5 == bound
    for value, expected in ((height, []), (np.nextafter(height, np.inf), [4])):
        (result,) = _run([_hand_case(value)], spec)
        assert np.flatnonzero(result.flags).tolist() == expected


@pytest.mark.parametrize(
    ("start", "step", "window"),
    [
        (7000.0, 0.1, 1.0),
        (-7000.0, 0.1, 1.0),
        # The steps are uneven by the rounding of the coordinates, far more than 1e-9 of the window.
        (1e6, 1.7e-6, 1.7e-5),
        # A window given with ten digits is narrower than ten steps, by far more than rounding.
        (0.0, 1.0 / 3.0, 3.333333333),
    ],
)
def test_ten_steps_hold_five_points_to_each_side(start: float, step: float, window: float) -> None:
    """Every point away from the ends is judged with ten neighbours and none with eleven."""
    axis = start + step * np.arange(400.0)
    values = np.where(np.arange(400) % 2, 1.0, -1.0) + 1e-3 * np.random.default_rng(0).random(400)
    none = np.zeros(400, dtype=np.bool_)
    for needed, inner in ((10, True), (11, False)):
        # A threshold this low flags every point that is judged.
        spec = DeglitchSpec(window_x=window, k_mad=1e-6, min_neighbours=needed)
        (result,) = _run([(axis, values, none)], spec)
        assert result.flags is not None
        assert np.all(result.flags[5:-5] == inner)
        assert not result.flags[:5].any()
        assert not result.flags[-5:].any()


# What each wrong version changes, and one input that shows it, from the first run over all inputs:
#   k_mad 5                       height 6.2 on paper, and by chance seeds 30 and 43
#   k_mad 7                       height 7.3 on paper, no seed
#   window shifted by one point   37 seeds, the first is 11
#   own point in the window       height 7.3 on paper and 38 seeds, the first is 3
#   five points to each side      47 seeds, the first is 3
# All seeds of the last three have strongly uneven steps: with ten neighbours and
# spikes of 20, one wrong neighbour changes no flag on the other axes.
WRONG = {
    "k_mad 5": ({"k_mad": 5.0}, "height 6.2"),
    "k_mad 7": ({"k_mad": 7.0}, "height 7.3"),
    "window shifted by one point": ({"shift": 1}, "seed 11"),
    "own point in the window": ({"own_point": True}, "seed 3"),
    "five points to each side": ({"fixed_points": 5}, "seed 3"),
}


@pytest.mark.parametrize("name", list(WRONG))
def test_the_inputs_tell_a_wrong_version(
    name: str,
    spectra: list[Spectrum],
    results: list[DeglitchResult],
) -> None:
    """Each wrong version of the reference differs from the engine on an input above."""
    change, where = WRONG[name]
    differs = []
    for height in (20.0, 7.3, 6.2):
        case = _hand_case(height)
        (right,) = _run([case], DeglitchSpec(window_x=4.0))
        assert right.flags is not None
        flags, _ = reference.flag(*case, **{"window_x": 4.0, **change})
        if not np.array_equal(right.flags, flags):
            differs.append(f"height {height}")
    for seed in SEEDS:
        right = results[seed]
        assert right.flags is not None
        flags, _ = reference.flag(*spectra[seed], **{"window_x": _window(seed), **change})
        if not np.array_equal(right.flags, flags):
            differs.append(f"seed {seed}")
    assert where in differs, differs


def test_equal_bits_at_every_thread_count(spectra: list[Spectrum]) -> None:
    spec = DeglitchSpec(window_x=10.0)
    runs = [_run(spectra, spec, threads) for threads in (1, 2, 8)]
    for one, *others in zip(*runs, strict=True):
        assert one.flags is not None
        for other in others:
            assert np.array_equal(one.flags, other.flags)
            floors = np.array([one.noise_floor, other.noise_floor]).view(np.uint64)
            assert floors[0] == floors[1]


def _bad_items() -> dict[str, Spectrum]:
    axis = np.arange(20.0)
    noise = np.random.default_rng(3).standard_normal(20)
    none = np.zeros(20, dtype=np.bool_)
    two_left = np.ones(20, dtype=np.bool_)
    two_left[[4, 9]] = False
    repeated = axis.copy()
    repeated[7] = repeated[6]
    broken = axis.copy()
    broken[3] = np.nan
    return {
        "too_few_points": (axis, noise, two_left),
        "zero_noise_floor": (axis, np.full(20, 2.5), none),
        # A line has differences that are equal but for their rounding.
        "zero_noise_floor of a line": (axis, np.linspace(0.0, 3.3, 20), none),
        "invalid_axis": (repeated, noise, none),
        "invalid_axis, not finite": (broken, noise, none),
        "invalid_axis, one point": (axis[:1], noise[:1], none[:1]),
        "shape_mismatch": (axis[:-1], noise, none),
        "shape_mismatch of the mask": (axis, noise, none[:-1]),
        "noise_floor_overflow": (axis, np.where(axis % 2, 1.7e308, -1.7e308), none),
    }


@pytest.mark.parametrize("name", list(_bad_items()))
def test_bad_item_is_isolated(name: str) -> None:
    """An unusable spectrum among 1000 is an error at its place; the others have results."""
    axis = np.arange(64.0)
    rng = np.random.default_rng(11)
    good: list[Spectrum] = [
        (axis, rng.standard_normal(64), np.zeros(64, dtype=np.bool_)) for _ in range(1000)
    ]
    spec = DeglitchSpec(window_x=10.0)
    clean = _run(good, spec)
    batch = list(good)
    batch[417] = _bad_items()[name]
    found = _run(batch, spec)
    assert [result.index for result in found] == list(range(1000))
    assert [result.index for result in found if result.error is not None] == [417]
    bad = found[417]
    assert bad.flags is None
    assert bad.noise_floor is None
    assert bad.error is not None
    assert bad.error.kind == re.split("[, ]", name)[0]
    assert bad.error.message
    for before, after in zip(clean, found, strict=True):
        if after.index != 417:
            assert np.array_equal(before.flags, after.flags)
            assert before.noise_floor == after.noise_floor


def _calls(points: int) -> int:
    """Python and C function calls of one batch of three spectra."""
    spectra = [
        (np.arange(float(points)), np.random.default_rng(i).standard_normal(points))
        for i in (1, 2, 3)
    ]
    axes, values = [s[0] for s in spectra], [s[1] for s in spectra]
    spec = DeglitchSpec(window_x=10.0, k_mad=50.0)
    deglitch_batch(axes, values, None, spec, threads=1)
    seen = 0

    def count(_frame: object, event: str, _arg: object) -> None:
        nonlocal seen
        seen += event in {"call", "c_call"}

    sys.setprofile(count)
    try:
        deglitch_batch(axes, values, None, spec, threads=1)
    finally:
        sys.setprofile(None)
    return seen


def test_no_python_loop() -> None:
    """The work is one native call that is audited and lets other Python threads run."""
    assert _calls(100) == _calls(20_000), "the Python side does not depend on the points"

    source = ROOT / "crates" / "spectrafit-core" / "src" / "lib.rs"
    notes = ROOT / "scripts" / "binding_audit_notes.toml"
    if source.is_file() and notes.is_file():
        assert "deglitch_batch" in tomllib.loads(notes.read_text(encoding="utf-8"))["pyfunctions"]
        text = source.read_text(encoding="utf-8")
        body = text[text.index("\nfn deglitch_batch(") :]
        assert "enter_core(py," in body[: body.index("\n}\n")]

    rng = np.random.default_rng(5)
    axes = [np.arange(1000.0)] * 1000
    values = list(rng.standard_normal((1000, 1000)))
    spec = DeglitchSpec(window_x=10.0).model_dump_json()

    def spin(seconds: float | None) -> float:
        """Rate of a counting thread while the engine works, or while this thread sleeps."""
        stop = threading.Event()
        ticks = 0

        def run() -> None:
            nonlocal ticks
            while not stop.is_set():
                ticks += 1

        thread = threading.Thread(target=run)
        thread.start()
        start = time.perf_counter()
        if seconds is None:
            # One worker leaves the counting thread a core of its own.
            _core.deglitch_batch(axes, values, None, spec, threads=1)
        else:
            time.sleep(seconds)
        elapsed = time.perf_counter() - start
        stop.set()
        thread.join()
        return ticks / elapsed

    idle = spin(0.2)
    busy = spin(None)
    assert busy >= 0.2 * idle, f"{busy:.0f}/s during the call, {idle:.0f}/s idle"


def test_an_absent_mask_excludes_nothing() -> None:
    axis, values, excluded = _spectrum(0)
    spec = DeglitchSpec(window_x=10.0)
    (without,) = deglitch_batch([axis], [values], None, spec)
    (with_one,) = deglitch_batch([axis], [values], [excluded], spec)
    assert np.array_equal(without.flags, with_one.flags)


def test_lists_and_strided_arrays_are_read() -> None:
    axis, values, excluded = _hand_case(20.0)
    spec = DeglitchSpec(window_x=4.0)
    wide = np.stack([values, values], axis=1)
    for given in (values.tolist(), wide[:, 0], values.astype(np.float32)):
        (result,) = deglitch_batch([axis.tolist()], [given], [excluded.tolist()], spec)
        assert np.flatnonzero(result.flags).tolist() == [4]


def test_a_masked_point_is_refused() -> None:
    """The mask of a NumPy array is not read; excluded points have an argument of their own."""
    axis, values, excluded = _hand_case(20.0)
    spec = DeglitchSpec(window_x=4.0)
    (result,) = deglitch_batch([axis], [np.ma.MaskedArray(values, excluded)], None, spec)
    assert np.flatnonzero(result.flags).tolist() == [4]
    hidden = np.arange(9) == 4
    for name, given in (
        ("axes", ([np.ma.MaskedArray(axis, hidden)], [values], [excluded])),
        ("spectra", ([axis], [np.ma.MaskedArray(values, hidden)], [excluded])),
        ("excluded", ([axis], [values], [np.ma.MaskedArray(excluded, hidden)])),
    ):
        with pytest.raises(SpecificationError, match=rf"{name}\[0\] has masked points"):
            deglitch_batch(*given, spec)


def test_an_empty_batch_is_empty() -> None:
    assert deglitch_batch([], [], [], DeglitchSpec(window_x=1.0)) == []


@pytest.mark.parametrize(
    "change",
    [
        {"window_x": 0.0},
        {"window_x": float("inf")},
        {"k_mad": 0.0},
        {"k_mad": float("nan")},
        {"min_neighbours": 1},
        {"window": 3.0},
    ],
)
def test_a_wrong_spec_is_refused(change: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        DeglitchSpec(**{"window_x": 1.0, **change})


@pytest.mark.parametrize(
    "spec",
    [
        '{"window_x": 0.0, "k_mad": 6.0, "min_neighbours": 3}',
        '{"window_x": 1.0, "k_mad": -1.0, "min_neighbours": 3}',
        '{"window_x": 1.0, "k_mad": 6.0, "min_neighbours": 1}',
    ],
)
def test_the_engine_refuses_a_wrong_spec_itself(spec: str) -> None:
    axis, values, _ = _hand_case(20.0)
    with pytest.raises(SpecificationError) as caught:
        _core.deglitch_batch([axis], [values], None, spec)
    assert caught.value.kind == "invalid_option"
    with pytest.raises(ParseError):
        _core.deglitch_batch([axis], [values], None, '{"window": 1.0}')


def test_a_wrong_call_is_refused_as_a_whole() -> None:
    axis, values, excluded = _hand_case(20.0)
    spec = DeglitchSpec(window_x=4.0)
    with pytest.raises(SpecificationError, match="2 spectra"):
        deglitch_batch([axis], [values, values], None, spec)
    with pytest.raises(SpecificationError, match="masks"):
        deglitch_batch([axis], [values], [excluded, excluded], spec)
    with pytest.raises(SpecificationError, match="threads"):
        deglitch_batch([axis], [values], None, spec, threads=0)


def test_a_result_holds_flags_or_an_error() -> None:
    with pytest.raises(ValidationError, match="either"):
        DeglitchResult(index=0)
