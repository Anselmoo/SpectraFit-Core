"""The ``kinetics`` category: decays, their integrals, a shifted line and a Hill curve."""

from __future__ import annotations

import pytest
from oracles import cases
from oracles.backends import get_backends

_CASES = [c for c in cases.build_catalog() if c.category == "kinetics"]


def test_one_case_per_shape_at_the_end_of_the_catalogue() -> None:
    """All families draw from one random stream, so a later one leaves the cases before it alone."""
    assert cases.FAMILIES[-1].category == "kinetics"
    assert [c.comp_true[0].model for c in _CASES] == [
        "pci_approx",
        "exp_conv_exp",
        "exp_gaussian_left",
        "exp_conv_exp_step",
        "exp_gaussian_step",
        "hill",
        "irf_exp",
    ]


@pytest.mark.parametrize("case", _CASES, ids=lambda c: c.id)
def test_every_backend_finds_the_true_curve(case: cases.BenchCase) -> None:
    truth = case.true_params
    fits = {type(b).__name__ + str(i): b.fit(case, 1) for i, b in enumerate(get_backends())}
    assert fits
    for name, fit in fits.items():
        assert fit.success, name
        for key, value in truth.items():
            assert fit.params[key] == pytest.approx(value, rel=0.1, abs=0.05), (name, key)
