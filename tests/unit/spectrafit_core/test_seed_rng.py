"""Seed and random-number contract.

``solver="global"`` without a seed draws one from operating-system entropy and
records it with ``seed_drawn=True``; two unseeded fits record different seeds;
the recorded seed replays the fit bit for bit; an explicit seed is recorded as
given; the deterministic solvers carry no ``rng`` record; the seed is validated
to ``0 <= seed < 2**64``.
"""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError
from spectrafit_core import (
    FitGraph,
    FitOptions,
    FitResult,
    MeasurementData,
    RngRecord,
    fit,
)
from spectrafit_core.batch import fit_batch
from spectrafit_core.compose import compose, gaussian


def _graph() -> FitGraph:
    return compose(
        [gaussian("g", amplitude=1.0, center=-1.0, sigma=1.5)],
    ).build()


def _data() -> MeasurementData:
    x = np.linspace(-3.0, 3.0, 80)
    y = 4.0 * np.exp(-((x - 0.8) ** 2) / (2.0 * 0.16))
    return MeasurementData(x=x.tolist(), y=y.tolist())


def _global(seed: int | None) -> FitResult:
    return fit(_graph(), _data(), FitOptions(solver="global", max_iterations=30, seed=seed))


def _fingerprint(result: FitResult) -> tuple[list[tuple[str, str]], str, int]:
    """Bit patterns a replay must reproduce: parameter values, chi2 and ``n_iter``."""
    params = [(k, p.value.hex()) for k, p in sorted(result.parameters.items())]
    return params, result.chi2.hex(), result.n_iter


def test_unseeded_fits_draw_different_seeds_and_record_them() -> None:
    a, b = _global(None).rng, _global(None).rng
    assert isinstance(a, RngRecord)
    assert isinstance(b, RngRecord)
    assert a.algorithm == "lcg64_mmix_v1"
    assert a.seed_drawn is True
    assert b.seed_drawn is True
    assert a.draws > 0
    assert a.seed != b.seed


def test_recorded_seed_replays_bit_for_bit() -> None:
    drawn = _global(None)
    assert drawn.rng is not None
    replay = _global(drawn.rng.seed)
    assert _fingerprint(drawn) == _fingerprint(replay)
    assert drawn.model_dump(exclude={"rng"}) == replay.model_dump(exclude={"rng"})
    assert replay.rng is not None
    assert (replay.rng.seed, replay.rng.draws) == (drawn.rng.seed, drawn.rng.draws)
    assert replay.rng.seed_drawn is False


def test_explicit_42_is_recorded_as_given() -> None:
    a, b = _global(42), _global(42)
    assert a.rng is not None
    assert (a.rng.algorithm, a.rng.seed, a.rng.seed_drawn) == ("lcg64_mmix_v1", 42, False)
    assert _fingerprint(a) == _fingerprint(b)


def test_seed_7_is_recorded() -> None:
    rng = _global(7).rng
    assert rng is not None
    assert rng.seed == 7


@pytest.mark.parametrize("solver", ["lm", "trf", "varpro", "irls:huber"])
def test_deterministic_solvers_have_no_rng(solver: str) -> None:
    assert fit(_graph(), _data(), FitOptions(solver=solver, seed=5)).rng is None


@pytest.mark.parametrize("seed", [-1, 2**64])
def test_seed_range(seed: int) -> None:
    with pytest.raises(ValidationError, match="seed"):
        FitOptions(seed=seed)


def test_large_seed_crosses_the_boundary_exactly() -> None:
    seed = 2**64 - 12_345
    rng = _global(seed).rng
    assert rng is not None
    assert rng.seed == seed


def test_rng_record_is_strict() -> None:
    with pytest.raises(ValidationError):
        RngRecord.model_validate(
            {"algorithm": "pcg64", "seed": 1, "draws": 1, "seed_drawn": False},
        )
    with pytest.raises(ValidationError):
        RngRecord.model_validate(
            {
                "algorithm": "lcg64_mmix_v1",
                "seed": 1,
                "draws": 1,
                "seed_drawn": False,
                "state": 3,
            },
        )


def test_batch_items_draw_their_own_seeds_and_replay() -> None:
    options = FitOptions(solver="global", max_iterations=30)
    items = fit_batch(_graph(), [_data(), _data()], options, threads=2)
    results = [item for item in items if isinstance(item, FitResult)]
    assert len(results) == 2
    records = [r.rng for r in results]
    assert all(rec is not None and rec.seed_drawn for rec in records)
    assert records[0] is not None
    assert records[1] is not None
    assert records[0].seed != records[1].seed
    for result, rec in zip(results, records, strict=True):
        assert rec is not None
        assert _fingerprint(result) == _fingerprint(_global(rec.seed))
