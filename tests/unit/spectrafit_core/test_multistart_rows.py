"""Multi-start with many starts: row ``i`` is start ``i``, and a bad row stays alone."""

from __future__ import annotations

import json

import numpy as np
from spectrafit_core import FitOptions, _core
from spectrafit_core.compose import compose, gaussian

_GRAPH = compose([gaussian("g", amplitude=2.0, center=0.0, sigma=0.8)]).build().model_dump_json()
_KEYS = ["g.amplitude", "g.center", "g.sigma"]
_X = np.linspace(-4.0, 4.0, 120)
_Y = 3.0 * np.exp(-((_X - 0.5) ** 2) / 0.72) + 0.02 * np.random.default_rng(3).standard_normal(120)


def _rows(starts: np.ndarray, options: str) -> list[dict[str, object]]:
    out = json.loads(
        _core.fit_multistart_arrays(_GRAPH, starts, _X, _Y, None, [_X.size], 1, options),
    )
    assert out["free_keys"] == _KEYS
    return out["rows"]


def _single(start: np.ndarray, options: str) -> object:
    graph = json.loads(_GRAPH)
    for key, value in zip(_KEYS, start, strict=True):
        graph["nodes"][0]["parameters"][key.split(".")[1]]["value"] = float(value)
    return json.loads(_core.fit_arrays(json.dumps(graph), _X, _Y, None, [_X.size], 1, options))


def _starts() -> np.ndarray:
    return np.random.default_rng(11).uniform([1.0, -2.0, 0.3], [4.0, 2.0, 1.5], size=(256, 3))


def test_each_of_256_rows_is_the_fit_of_its_start() -> None:
    """One iteration keeps every row close to its own start, so a reordering shows."""
    options = FitOptions(max_iterations=1).model_dump_json()
    starts = _starts()
    rows = _rows(starts, options)
    assert [row["index"] for row in rows] == list(range(256))
    for i, row in enumerate(rows):
        assert row["result"] == _single(starts[i], options), i


def test_a_bad_start_fails_its_row_and_no_other() -> None:
    options = FitOptions().model_dump_json()
    starts = _starts()
    starts[100, 2] = np.nan
    rows = _rows(starts, options)
    assert len(rows) == 256
    assert "g.sigma" in str(rows[100]["error"])
    for i, row in enumerate(rows):
        if i != 100:
            assert row["result"] == _single(starts[i], options), i


def test_start_values_land_on_the_free_keys_and_a_fixed_value_stays() -> None:
    r"""``init_fit`` is the model at the start: the start's values and the fixed one.

    The reference is the Gaussian $a \exp(-(x - c)^2 / (2 s^2))$ in NumPy.
    With ``center`` fixed, column 0 of ``starts`` is the amplitude and column 1
    the width.
    """
    graph = json.loads(_GRAPH)
    graph["nodes"][0]["parameters"]["center"] = {
        "value": 0.25,
        "min": None,
        "max": None,
        "vary": False,
    }
    starts = np.array([[1.5, 0.4], [4.0, 1.3]])
    raw = _core.fit_multistart_arrays(
        json.dumps(graph),
        starts,
        _X,
        _Y,
        None,
        [_X.size],
        1,
        FitOptions().model_dump_json(),
    )
    out = json.loads(raw)
    assert out["free_keys"] == ["g.amplitude", "g.sigma"]
    for (amplitude, sigma), row in zip(starts, out["rows"], strict=True):
        result = row["result"]
        expected = amplitude * np.exp(-((_X - 0.25) ** 2) / (2.0 * sigma**2))
        np.testing.assert_allclose(result["init_fit"], expected, rtol=1e-12, atol=1e-15)
        assert result["parameters"]["g.center"]["value"] == 0.25
