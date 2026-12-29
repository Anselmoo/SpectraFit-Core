"""A bad ``sigma`` is refused by the engine with a typed error naming where.

The payloads go to ``_core.fit`` as raw JSON, past the Pydantic validation.
"""

from __future__ import annotations

import json

import pytest
from spectrafit_core import FitOptions, _core
from spectrafit_core.compose import compose, gaussian
from spectrafit_core.exceptions import SpecificationError

_GRAPH = compose([gaussian("g", amplitude=2.5, center=0.2, sigma=0.9)]).build().model_dump_json()
_OPTIONS = FitOptions(max_iterations=5).model_dump_json()


def _refusal(sigma: list[float]) -> SpecificationError:
    good = {"x": [[0.0], [1.0], [2.0], [3.0]], "y": [1.0, 2.0, 1.5, 0.5]}
    bad = {**good, "sigma": sigma}
    with pytest.raises(SpecificationError) as info:
        _core.fit(_GRAPH, json.dumps([good, bad]), _OPTIONS)
    return info.value


def test_sigma_of_another_length_names_dataset_and_lengths() -> None:
    error = _refusal([0.1, 0.1, 0.1])
    assert error.kind == "sigma_length_mismatch"
    assert "dataset 1" in str(error)
    assert "3 entries, expected 4" in str(error)


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_non_positive_sigma_names_dataset_and_index(bad: float) -> None:
    error = _refusal([0.1, 0.1, bad, 0.1])
    assert error.kind == "non_positive_sigma"
    assert "dataset 1" in str(error)
    assert "sigma[2]" in str(error)
