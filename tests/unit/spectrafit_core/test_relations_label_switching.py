r"""Two equal peaks have no names of their own until an order gives them some.

An ensemble of 32 walkers with the affine stretch move (Goodman and Weare 2010) draws 4000 steps from
the posterior of two equal Gaussians. The likelihood is written in NumPy and compared with the engine;
the prior is a box, with the relations of the graph on top.

A walker never crosses from one name to the other by itself, since the region between is too improbable. So half of
the walkers start with the names exchanged: without an order both halves are equally good answers and
stay, with it one of them has no probability at all.
"""

from __future__ import annotations

import numpy as np
import pytest
import spectrafit_core as sc

X = np.linspace(-4.0, 4.0, 120)
WIDTH = 0.5
DISTANCE = 0.8 * 2.3548 * WIDTH
NOISE = 1.0 / 30.0
WALKERS, STEPS, BURN_IN = 32, 4000, 1000
NAMES = ("a.amplitude", "a.center", "a.sigma", "b.amplitude", "b.center", "b.sigma")
TRUTH = np.array([1.0, -DISTANCE / 2, WIDTH, 1.0, DISTANCE / 2, WIDTH])
LOW = np.array([0.0, -4.0, 0.05] * 2)
HIGH = np.array([10.0, 4.0, 3.0] * 2)
EXCHANGED = [3, 4, 5, 0, 1, 2]


def curves(p: np.ndarray) -> np.ndarray:
    """One curve per row of parameters."""
    a, c, s, b, d, t = (p[:, i, None] for i in range(6))
    first = a * np.exp(-0.5 * ((X - c) / s) ** 2)
    return first + b * np.exp(-0.5 * ((X - d) / t) ** 2)


def graph(*, ordered: bool) -> sc.FitGraph:
    def peak(name: str, start: np.ndarray, at: int) -> sc.ModelNodeSpec:
        parameters = {
            key.split(".")[1]: sc.Parameter(value=start[i], min=LOW[i], max=HIGH[i])
            for i, key in enumerate(NAMES)
            if i // 3 == at
        }
        return sc.ModelNodeSpec(id=name, model_type=sc.ModelType.GAUSSIAN, parameters=parameters)

    relations = [sc.Relation.ordered("a.center", "b.center")] if ordered else []
    nodes = [peak("a", TRUTH, 0), peak("b", TRUTH, 1)]
    return sc.FitGraph(nodes=nodes, relations=relations)


def ensemble(model: sc.FitGraph, seed: int) -> np.ndarray:
    """The draws after the burn-in, as ``(step, walker, parameter)``."""
    rng = np.random.default_rng(seed)
    y = curves(TRUTH[None])[0] + rng.normal(size=X.size) * NOISE

    def log_posterior(p: np.ndarray) -> np.ndarray:
        inside = ((p >= LOW) & (p <= HIGH)).all(axis=1)
        for relation in model.relations:
            inside &= [relation.holds(dict(zip(NAMES, row, strict=True))) for row in p]
        misfit = (curves(np.where(inside[:, None], p, TRUTH)) - y) / NOISE
        return np.where(inside, -0.5 * (misfit**2).sum(axis=1), -np.inf)

    walkers = np.tile(TRUTH, (WALKERS, 1))
    walkers[WALKERS // 2 :] = TRUTH[EXCHANGED]
    walkers += 0.02 * rng.normal(size=walkers.shape)
    # A walker that the prior leaves no probability starts at the names that are left.
    refused = np.isneginf(log_posterior(walkers))
    walkers[refused] = walkers[refused][:, EXCHANGED]
    while (outside := np.isneginf(log_posterior(walkers))).any():
        walkers[outside] = TRUTH + 0.02 * rng.normal(size=(outside.sum(), len(NAMES)))
    current = log_posterior(walkers)

    halves = np.arange(WALKERS).reshape(2, -1)
    draws = np.empty((STEPS, WALKERS, len(NAMES)))
    for step in range(STEPS):
        for own, other in (halves, halves[::-1]):
            stretch = (1.0 + rng.random(own.size)) ** 2 / 2.0
            partner = walkers[rng.choice(other, own.size)]
            proposed = partner + stretch[:, None] * (walkers[own] - partner)
            there = log_posterior(proposed)
            gain = (len(NAMES) - 1) * np.log(stretch) + there - current[own]
            taken = np.log(rng.random(own.size)) < gain
            walkers[own[taken]] = proposed[taken]
            current[own[taken]] = there[taken]
        draws[step] = walkers
    return draws[BURN_IN:]


def bimodality(values: np.ndarray) -> float:
    """Sarle's coefficient: 1/3 for a normal distribution, 5/9 for an even one, 1 for two points."""
    d = values - values.mean()
    second = (d**2).mean()
    skewness = (d**3).mean() / second**1.5
    return float((skewness**2 + 1.0) / ((d**4).mean() / second**2))


@pytest.fixture(scope="module")
def draws() -> dict[bool, np.ndarray]:
    return {ordered: ensemble(graph(ordered=ordered), seed=7) for ordered in (False, True)}


def test_the_likelihood_is_that_of_the_engine() -> None:
    rng = np.random.default_rng(3)
    points = TRUTH + 0.1 * rng.normal(size=(20, len(NAMES)))
    data = sc.MeasurementData(x=X.tolist(), y=np.zeros(X.size).tolist())
    for point, curve in zip(points, curves(points), strict=True):
        values = dict(zip(NAMES, point.tolist(), strict=True))
        got = np.asarray(sc.evaluate(graph(ordered=True), values, data))
        np.testing.assert_allclose(got, curve, rtol=0.0, atol=1e-14)


def test_without_an_order_the_names_are_exchanged_in_half_of_the_draws(
    draws: dict[bool, np.ndarray],
) -> None:
    exchanged = draws[False][:, :, 1] > draws[False][:, :, 4]
    assert 0.3 <= exchanged.mean() <= 0.7
    assert bimodality(draws[False][:, :, 1].ravel()) > 0.555


def test_with_an_order_no_draw_exchanges_them(draws: dict[bool, np.ndarray]) -> None:
    gaps = draws[True][:, :, 4] - draws[True][:, :, 1]
    assert (gaps >= 0.0).all()
    assert (draws[True][:, :, 1] > draws[True][:, :, 4]).mean() == 0.0
    # The walkers do move: a chain that stands still has one mode as well.
    assert np.ptp(draws[True][:, :, 1], axis=0).min() > 0.02


def test_with_an_order_the_lower_centre_has_one_mode(draws: dict[bool, np.ndarray]) -> None:
    assert bimodality(draws[True][:, :, 1].ravel()) < 0.555


def test_every_draw_keeps_a_gap_and_a_ratio() -> None:
    """The heights are equal, so a ratio of at most 1 cuts the posterior in half."""
    ratio = sc.Relation.ratio("b.amplitude", "a.amplitude", 0.9, 1.0)
    order = sc.Relation.ordered("a.center", "b.center", gap=0.9)
    limited = sc.FitGraph(nodes=graph(ordered=True).nodes, relations=[order, ratio])
    a, c, _, b, d, _ = np.moveaxis(ensemble(limited, seed=8), -1, 0)
    assert (d - c >= 0.9).all()
    assert ((b / a >= 0.9) & (b / a <= 1.0)).all()
    # The limits are felt: draws come close to each of them.
    assert (b / a).max() > 0.999
    assert (d - c).min() < 0.901
